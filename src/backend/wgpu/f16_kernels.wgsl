enable f16;

@group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> b: array<f16>;
@group(0) @binding(2) var<storage, read> c: array<f16>;
@group(0) @binding(3) var<storage, read_write> out: array<f16>;
@group(0) @binding(4) var<storage, read> p: array<u32>;
@group(0) @binding(5) var<storage, read_write> status: array<atomic<u32>>;

// A grid is folded into rows of at most 65535 workgroups, the most one dispatch
// dimension may hold. These recover the flat index.
fn invocation(gid: vec3<u32>) -> u32 { return gid.x + gid.y * (65535u * 256u); }
fn group_index(group: vec3<u32>) -> u32 { return group.x + group.y * 65535u; }

fn address(logical: u32, base: u32) -> u32 {
    var rem = logical;
    var addr = p[base];
    var axis = p[base + 1u];
    loop {
        if (axis == 0u) { break; }
        axis -= 1u;
        let dim = p[base + 2u + axis];
        addr += (rem % dim) * p[base + 10u + axis];
        rem /= dim;
    }
    return addr;
}

fn address_fast(logical: u32, base: u32, contiguous: bool) -> u32 {
    if (contiguous) { return p[base] + logical; }
    return address(logical, base);
}

fn address_reduced(logical: u32, base: u32, axis: u32, value: u32) -> u32 {
    var rem = logical;
    var addr = p[base];
    var i = p[base + 1u];
    loop {
        if (i == 0u) { break; }
        i -= 1u;
        if (i == axis) {
            addr += value * p[base + 10u + i];
        } else {
            let dim = p[base + 2u + i];
            addr += (rem % dim) * p[base + 10u + i];
            rem /= dim;
        }
    }
    return addr;
}

fn address_reduced_fast(logical: u32, base: u32, axis: u32, value: u32, width: u32, contiguous: bool) -> u32 {
    if (contiguous) { return p[base] + logical * width + value; }
    return address_reduced(logical, base, axis, value);
}

fn batch_address(batch: u32, base: u32) -> u32 {
    let rank = p[base + 1u];
    var rem = batch;
    var addr = p[base];
    var axis = rank - 2u;
    loop {
        if (axis == 0u) { break; }
        axis -= 1u;
        let dim = p[base + 2u + axis];
        addr += (rem % dim) * p[base + 10u + axis];
        rem /= dim;
    }
    return addr;
}

@compute @workgroup_size(256)
fn f16_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = invocation(gid);
    if (i >= p[0]) { return; }
    out[address_fast(i, 26u, p[4] != 0u)] = a[address_fast(i, 8u, p[3] != 0u)];
}

@compute @workgroup_size(256)
fn f16_full(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (invocation(gid) < p[0]) { out[invocation(gid)] = f16(bitcast<f32>(p[3])); }
}

@compute @workgroup_size(256)
fn f16_binary(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = invocation(gid);
    if (i >= p[0]) { return; }
    let x = f32(a[address_fast(i, 8u, p[5] != 0u)]);
    let y = f32(b[address_fast(i, 26u, p[5] != 0u)]);
    let z = apply_binary(p[2], x, y);
    out[i] = f16(z);
}

@compute @workgroup_size(256)
fn f16_binary_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = invocation(gid);
    if (i >= p[0]) { return; }
    let x = f32(a[address_fast(i, 8u, p[5] != 0u)]);
    let y = bitcast<f32>(p[3]);
    let z = apply_binary(p[2], x, y);
    out[i] = f16(z);
}

@compute @workgroup_size(256)
fn f16_unary(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = invocation(gid);
    if (i >= p[0]) { return; }
    let x = f32(a[address_fast(i, 8u, p[5] != 0u)]);
    let z = apply_unary(p[2], x);
    out[i] = f16(z);
}

var<workgroup> reduce_shared: array<f32, 256>;

@compute @workgroup_size(256)
fn f16_reduce(@builtin(local_invocation_id) local: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
    let oi = group_index(group);
    if (oi >= p[0]) { return; }
    let count = p[4];
    var value = reduce_identity(p[2]);
    // In order, for the same reason as in `kernels.wgsl`.
    if (p[2] == 4u) {
        if (local.x == 0u) {
            let start = address_reduced(oi, 8u, p[3], 0u);
            let step = p[18u + p[3]];
            for (var i = 0u; i < count; i += 1u) { value *= f32(a[start + i * step]); }
            out[oi] = f16(value);
        }
        return;
    }
    var k = local.x;
    loop {
        if (k >= count) { break; }
        let x = f32(a[address_reduced_fast(oi, 8u, p[3], k, count, p[5] != 0u)]);
        value = reduce_combine(p[2], value, x);
        k += 256u;
    }
    reduce_shared[local.x] = value;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (local.x < stride) {
            reduce_shared[local.x] = reduce_combine(p[2], reduce_shared[local.x], reduce_shared[local.x + stride]);
        }
        workgroupBarrier();
        stride /= 2u;
    }
    if (local.x == 0u) {
        value = reduce_shared[0];
        if (p[2] == 1u) { value /= f32(count); }
        out[oi] = f16(value);
    }
}

@compute @workgroup_size(256)
fn f16_matmul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let oi = invocation(gid);
    if (oi >= p[0]) { return; }
    let m_size = p[2]; let n_size = p[3]; let k_size = p[4];
    let n = oi % n_size; let m = (oi / n_size) % m_size; let batch = oi / (m_size * n_size);
    let ar = p[9]; let br = p[27];
    let abase = batch_address(batch, 8u) + m * p[18u + ar - 2u];
    let bbase = batch_address(batch, 26u) + n * p[36u + br - 1u];
    var sum = 0.0;
    var k = 0u;
    loop {
        if (k >= k_size) { break; }
        sum += f32(a[abase + k * p[18u + ar - 1u]]) * f32(b[bbase + k * p[36u + br - 2u]]);
        k += 1u;
    }
    out[oi] = f16(sum);
}

var<workgroup> row_shared: array<f32, 256>;

@compute @workgroup_size(256)
fn f16_softmax(@builtin(local_invocation_id) local: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
    let row = group_index(group);
    if (row >= p[2]) { return; }
    let width = p[3]; let start = row * width;
    var maximum = bitcast<f32>(0xff800000u);
    var k = local.x;
    loop {
        if (k >= width) { break; }
        maximum = nan_max(maximum, f32(a[address_fast(start + k, 8u, p[5] != 0u)]));
        k += 256u;
    }
    row_shared[local.x] = maximum;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (local.x < stride) { row_shared[local.x] = nan_max(row_shared[local.x], row_shared[local.x + stride]); }
        workgroupBarrier(); stride /= 2u;
    }
    maximum = row_shared[0];
    // Everyone must have read slot 0 before invocation 0 reuses it.
    workgroupBarrier();
    var total = 0.0;
    k = local.x;
    loop {
        if (k >= width) { break; }
        total += exp(f32(a[address_fast(start + k, 8u, p[5] != 0u)]) - maximum);
        k += 256u;
    }
    row_shared[local.x] = total;
    workgroupBarrier(); stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (local.x < stride) { row_shared[local.x] += row_shared[local.x + stride]; }
        workgroupBarrier(); stride /= 2u;
    }
    k = local.x;
    loop {
        if (k >= width) { break; }
        let value = exp(f32(a[address_fast(start + k, 8u, p[5] != 0u)]) - maximum) / row_shared[0];
        out[start + k] = f16(select(value, 0.0, is_inf(maximum) && maximum < 0.0));
        k += 256u;
    }
}

@compute @workgroup_size(256)
fn f16_layer_norm(@builtin(local_invocation_id) local: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
    let row = group_index(group);
    if (row >= p[2]) { return; }
    let width = p[3]; let start = row * width;
    var partial = 0.0;
    var k = local.x;
    loop { if (k >= width) { break; } partial += f32(a[address_fast(start + k, 8u, p[5] != 0u)]); k += 256u; }
    row_shared[local.x] = partial; workgroupBarrier();
    var stride = 128u;
    loop { if (stride == 0u) { break; } if (local.x < stride) { row_shared[local.x] += row_shared[local.x + stride]; } workgroupBarrier(); stride /= 2u; }
    let mean = row_shared[0] / f32(width);
    // Everyone must have read slot 0 before invocation 0 reuses it.
    workgroupBarrier();
    partial = 0.0; k = local.x;
    loop { if (k >= width) { break; } let d = f32(a[address_fast(start + k, 8u, p[5] != 0u)]) - mean; partial += d * d; k += 256u; }
    row_shared[local.x] = partial; workgroupBarrier(); stride = 128u;
    loop { if (stride == 0u) { break; } if (local.x < stride) { row_shared[local.x] += row_shared[local.x + stride]; } workgroupBarrier(); stride /= 2u; }
    let inv_std = inverseSqrt(row_shared[0] / f32(width) + bitcast<f32>(p[4]));
    k = local.x;
    loop {
        if (k >= width) { break; }
        let normalized = (f32(a[address_fast(start + k, 8u, p[5] != 0u)]) - mean) * inv_std;
        out[start + k] = f16(normalized * f32(b[address_fast(k, 26u, p[5] != 0u)]) + f32(c[address_fast(k, 44u, p[5] != 0u)]));
        k += 256u;
    }
}

fn addr4(base: u32, n: u32, ch: u32, y: u32, x: u32) -> u32 {
    return p[base] + n*p[base+10u] + ch*p[base+11u] + y*p[base+12u] + x*p[base+13u];
}

@compute @workgroup_size(256)
fn f16_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let oi = invocation(gid) + p[1]; if (oi >= p[0]) { return; }
    let op=p[2]; let n_size=p[3]; let ic=p[4]; let ih=p[5]; let iw=p[6]; let oc=p[7];
    let kh_size=p[14]; let kw_size=p[15]; let oh_size=p[16]; let ow_size=p[17];
    let sh=p[22]; let sw=p[23]; let ph=p[24]; let pw=p[25]; let dh=p[32]; let dw=p[33];
    if (op <= 2u) {
        let ow=oi%ow_size; let oh=(oi/ow_size)%oh_size; let ch=(oi/(ow_size*oh_size))%oc; let n=oi/(ow_size*oh_size*oc);
        var value=select(0.0, bitcast<f32>(0xff800000u), op==1u); var ci=0u;
        loop { if (ci>=select(ic,1u,op!=0u)){break;} var ky=0u;
            loop {if(ky>=kh_size){break;} var kx=0u;
                loop {if(kx>=kw_size){break;} let sy=oh*sh+ky*dh; let sx=ow*sw+kx*dw;
                    if(sy>=ph && sx>=pw && sy-ph<ih && sx-pw<iw){let av=f32(a[addr4(8u,n,select(ci,ch,op!=0u),sy-ph,sx-pw)]);
                        if(op==0u){value += av*f32(b[addr4(26u,ch,ci,ky,kx)]);} else if(op==1u){if(pool_better(av,value)){value=av;}} else {value+=av;}}
                    kx+=1u;} ky+=1u;} ci+=1u;}
        if(op==2u){value/=f32(kh_size*kw_size);} out[oi]=f16(value); return;
    }
    if (op == 3u) {
        let x=oi%iw; let y=(oi/iw)%ih; let ci=(oi/(iw*ih))%ic; let n=oi/(iw*ih*ic); var sum=0.0;
        // The last tap belongs to the first output position, so counting taps
        // down adds the terms in output order.
        for (var co=0u; co<oc; co+=1u) {
            for (var ky=kh_size; ky>0u; ky-=1u) {
                let oh=window_pos(y,ky-1u,sh,dh,ph,oh_size); if (oh==NO_WINDOW) { continue; }
                for (var kx=kw_size; kx>0u; kx-=1u) {
                    let ow=window_pos(x,kx-1u,sw,dw,pw,ow_size); if (ow==NO_WINDOW) { continue; }
                    sum+=f32(a[addr4(8u,n,co,oh,ow)])*f32(b[addr4(26u,co,ci,ky-1u,kx-1u)]);
                }
            }
        }
        out[oi]=f16(sum); return;
    }
    if (op == 4u) {
        let kx=oi%kw_size; let ky=(oi/kw_size)%kh_size; let ci=(oi/(kw_size*kh_size))%ic; let co=oi/(kw_size*kh_size*ic); var sum=0.0; var n=0u;
        loop{if(n>=n_size){break;} var oh=0u; loop{if(oh>=oh_size){break;} var ow=0u; loop{if(ow>=ow_size){break;} let sy=oh*sh+ky*dh; let sx=ow*sw+kx*dw;
            if(sy>=ph&&sx>=pw&&sy-ph<ih&&sx-pw<iw){sum+=f32(a[addr4(8u,n,co,oh,ow)])*f32(b[addr4(26u,n,ci,sy-ph,sx-pw)]);} ow+=1u;} oh+=1u;} n+=1u;}
        out[oi]=f16(sum); return;
    }
    let x=oi%iw; let y=(oi/iw)%ih; let ch=(oi/(iw*ih))%ic; let n=oi/(iw*ih*ic); var sum=0.0;
    let current=f32(b[addr4(26u,n,ch,y,x)]);
    let rows=windows_over(y,sh,ph,kh_size,oh_size); let cols=windows_over(x,sw,pw,kw_size,ow_size);
    for (var oh=rows.x; oh<rows.y; oh+=1u) { for (var ow=cols.x; ow<cols.y; ow+=1u) {
        let grad=f32(a[addr4(8u,n,ch,oh,ow)]);
        if (op==6u) { sum+=grad/f32(kh_size*kw_size); continue; }
        var is_max=true; var before=true;
        for (var ky=0u; ky<kh_size; ky+=1u) { for (var kx=0u; kx<kw_size; kx+=1u) {
            let sy=oh*sh+ky; let sx=ow*sw+kx;
            if (sy<ph || sx<pw || sy-ph>=ih || sx-pw>=iw) { continue; }
            if (sy-ph==y && sx-pw==x) { before=false; continue; }
            let other=f32(b[addr4(26u,n,ch,sy-ph,sx-pw)]);
            if (pool_better(other,current) || (before && pool_equal(other,current))) { is_max=false; }
        } }
        if (is_max) { sum+=grad; }
    } }
    out[oi]=f16(sum);
}
