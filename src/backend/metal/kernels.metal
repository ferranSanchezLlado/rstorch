#include <metal_stdlib>
using namespace metal;

// Take the innermost coordinate off a row-major index: returns `rest % dim` and
// leaves `rest / dim`.
//
// Logical indices are 32-bit on purpose. The GPU has no 64-bit divider, and the
// emulation made strided kernels 5-8x slower; even an untaken 64-bit branch here
// costs as much. Every kernel decodes a thread position, and a dispatch is
// capped at `u32::MAX` threads, so nothing is lost. Strides and offsets stay
// 64-bit: a small view may sit deep inside a larger buffer.
static uint take_coord(thread uint& rest, ulong dim) {
    uint value = rest, size = uint(dim);
    rest = value / size;
    return value - rest * size;
}

static ulong view_offset(
    uint logical,
    constant ulong* dims,
    constant ulong* strides,
    uint rank,
    ulong offset
) {
    for (uint axis = rank; axis > 0; --axis)
        offset += take_coord(logical, dims[axis - 1]) * strides[axis - 1];
    return offset;
}

#define COPY_KERNEL(TYPE, NAME) \
kernel void copy_##NAME( \
    device const TYPE* src [[buffer(0)]], \
    device TYPE* dst [[buffer(1)]], \
    constant ulong* dims [[buffer(2)]], \
    constant ulong* strides [[buffer(3)]], \
    constant uint& rank [[buffer(4)]], \
    constant ulong& offset [[buffer(5)]], \
    constant ulong& len [[buffer(6)]], constant uint& contiguous [[buffer(7)]], \
    uint gid [[thread_position_in_grid]]) { \
    if (gid < len) dst[gid] = src[contiguous ? offset + gid : view_offset(gid, dims, strides, rank, offset)]; \
} \
kernel void copy_into_##NAME( \
    device const TYPE* src [[buffer(0)]], \
    device TYPE* dst [[buffer(1)]], \
    constant ulong* src_dims [[buffer(2)]], \
    constant ulong* src_strides [[buffer(3)]], \
    constant uint& src_rank [[buffer(4)]], \
    constant ulong& src_offset [[buffer(5)]], \
    constant ulong* dst_dims [[buffer(6)]], \
    constant ulong* dst_strides [[buffer(7)]], \
    constant uint& dst_rank [[buffer(8)]], \
    constant ulong& dst_offset [[buffer(9)]], \
    constant ulong& len [[buffer(10)]], constant uint& contiguous [[buffer(11)]], \
    uint gid [[thread_position_in_grid]]) { \
    if (gid < len) { \
        ulong from = contiguous ? src_offset + gid : view_offset(gid, src_dims, src_strides, src_rank, src_offset); \
        ulong to = contiguous ? dst_offset + gid : view_offset(gid, dst_dims, dst_strides, dst_rank, dst_offset); \
        dst[to] = src[from]; \
    } \
}

COPY_KERNEL(half, f16)
COPY_KERNEL(float, f32)
COPY_KERNEL(long, i64)
COPY_KERNEL(uchar, bool)

static uint logical_coord(uint logical, constant ulong* dims, uint rank, uint wanted) {
    for (uint axis = rank; axis > 0; --axis) {
        uint coord = take_coord(logical, dims[axis - 1]);
        if (axis - 1 == wanted) return coord;
    }
    return 0;
}

static ulong reduced_offset(
    uint outer, constant ulong* dims, constant ulong* strides,
    uint rank, uint reduced_axis, ulong offset
) {
    for (uint axis = rank; axis > 0; --axis) {
        uint a = axis - 1;
        if (a != reduced_axis) offset += take_coord(outer, dims[a]) * strides[a];
    }
    return offset;
}

static bool value_nan(half value) { return isnan(value); }
static bool value_nan(float value) { return isnan(value); }
static bool value_nan(long value) { (void)value; return false; }

// One thread per index; the smallest failing position wins, so the report names
// the first bad index in logical order whichever thread finds one first.
kernel void validate_indices(
    device const long* idx [[buffer(0)]], device atomic_uint* first_bad [[buffer(1)]],
    constant ulong* dims [[buffer(2)]], constant ulong* strides [[buffer(3)]],
    constant uint& rank [[buffer(4)]], constant ulong& offset [[buffer(5)]],
    constant ulong& len [[buffer(6)]], constant ulong& bound [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= len) return;
    long value = idx[view_offset(gid, dims, strides, rank, offset)];
    if (value < 0 || ulong(value) >= bound)
        atomic_fetch_min_explicit(first_bad, gid, memory_order_relaxed);
}

// IEEE `pow` as the CPU's `powf` defines it. MSL leaves a negative base and
// most of the special cases open, so they are decided here and the library is
// only asked for the magnitude.
static float raise(float base, float exponent) {
    if (exponent == 0.0f || base == 1.0f) return 1.0f;
    if (isnan(base) || isnan(exponent)) return NAN;
    float size = fabs(base), power = fabs(exponent), value;
    bool grows = (size > 1.0f) == (exponent > 0.0f);
    if (size == 1.0f) value = 1.0f;
    else if (size == 0.0f || isinf(size) || isinf(power)) value = grows ? INFINITY : 0.0f;
    else value = precise::pow(size, exponent);
    if ((as_type<uint>(base) >> 31) == 0) return value;
    // From 2^24 up every float is an even integer.
    bool whole = rint(power) == power;
    if (!whole && size != 0.0f && !isinf(size)) return NAN;
    bool odd = whole && power < 0x1p24f && (uint(power) & 1) != 0;
    return odd ? -value : value;
}
// Integer `pow` is declined by the host; this only lets the macro instantiate.
static long raise(long base, long exponent) { (void)exponent; return base; }

#define NUMERIC_KERNELS(TYPE, ACC, NAME, TO_ACC, FROM_ACC, ADD, SUB, MUL, DIV) \
kernel void binary_##NAME( \
    device const TYPE* lhs [[buffer(0)]], device const TYPE* rhs [[buffer(1)]], \
    device TYPE* out [[buffer(2)]], constant ulong* ld [[buffer(3)]], \
    constant ulong* ls [[buffer(4)]], constant uint& lr [[buffer(5)]], \
    constant ulong& lo [[buffer(6)]], constant ulong* rd [[buffer(7)]], \
    constant ulong* rs [[buffer(8)]], constant uint& rr [[buffer(9)]], \
    constant ulong& ro [[buffer(10)]], constant ulong& len [[buffer(11)]], \
    constant uint& op [[buffer(12)]], constant uint& contiguous [[buffer(13)]], uint gid [[thread_position_in_grid]]) { \
    if (gid >= len) return; \
    TYPE a = lhs[contiguous ? gid : view_offset(gid, ld, ls, lr, lo)]; \
    TYPE b = rhs[contiguous ? gid : view_offset(gid, rd, rs, rr, ro)]; \
    switch (op) { case 0: out[gid]=ADD(a,b); break; case 1: out[gid]=SUB(a,b); break; \
      case 2: out[gid]=MUL(a,b); break; case 3: out[gid]=DIV(a,b); break; \
      case 4: out[gid]=value_nan(a)?a:(value_nan(b)?b:(a>=b?a:b)); break; \
      case 5: out[gid]=value_nan(a)?a:(value_nan(b)?b:(a<=b?a:b)); break; \
      default: out[gid]=TYPE(raise(ACC(a),ACC(b))); } \
} \
kernel void scalar_##NAME( \
    device const TYPE* x [[buffer(0)]], device TYPE* out [[buffer(1)]], \
    constant ulong* d [[buffer(2)]], constant ulong* s [[buffer(3)]], \
    constant uint& r [[buffer(4)]], constant ulong& off [[buffer(5)]], \
    constant ulong& len [[buffer(6)]], constant ACC& scalar [[buffer(7)]], \
    constant uint& op [[buffer(8)]], constant uint& contiguous [[buffer(9)]], uint gid [[thread_position_in_grid]]) { \
    if (gid >= len) return; ACC a=TO_ACC(x[contiguous ? gid : view_offset(gid,d,s,r,off)]), b=scalar, v; \
    switch(op){case 0:v=ADD(a,b);break;case 1:v=SUB(a,b);break;case 2:v=MUL(a,b);break; \
      case 3:v=DIV(a,b);break;case 4:v=value_nan(a)?a:(value_nan(b)?b:(a>=b?a:b));break; \
      case 5:v=value_nan(a)?a:(value_nan(b)?b:(a<=b?a:b));break;default:v=raise(a,b);} \
    out[gid]=FROM_ACC(v); \
} \
kernel void compare_##NAME( \
    device const TYPE* lhs [[buffer(0)]], device const TYPE* rhs [[buffer(1)]], \
    device uchar* out [[buffer(2)]], constant ulong* ld [[buffer(3)]], \
    constant ulong* ls [[buffer(4)]], constant uint& lr [[buffer(5)]], \
    constant ulong& lo [[buffer(6)]], constant ulong* rd [[buffer(7)]], \
    constant ulong* rs [[buffer(8)]], constant uint& rr [[buffer(9)]], \
    constant ulong& ro [[buffer(10)]], constant ulong& len [[buffer(11)]], \
    constant uint& op [[buffer(12)]], constant uint& contiguous [[buffer(13)]], uint gid [[thread_position_in_grid]]) { \
    if(gid>=len)return; TYPE a=lhs[contiguous ? gid : view_offset(gid,ld,ls,lr,lo)],b=rhs[contiguous ? gid : view_offset(gid,rd,rs,rr,ro)]; \
    bool v; switch(op){case 0:v=a==b;break;case 1:v=a!=b;break;case 2:v=a<b;break; \
      case 3:v=a<=b;break;case 4:v=a>b;break;default:v=a>=b;} out[gid]=uchar(v); \
} \
kernel void reduce_##NAME( \
    device const TYPE* x [[buffer(0)]], device TYPE* out [[buffer(1)]], \
    constant ulong* d [[buffer(2)]], constant ulong* s [[buffer(3)]], \
    constant uint& r [[buffer(4)]], constant ulong& off [[buffer(5)]], \
    constant ulong& out_len [[buffer(6)]], constant uint& axis [[buffer(7)]], \
    constant uint& op [[buffer(8)]], constant uint& resume [[buffer(9)]], uint gid [[thread_position_in_grid]]) { \
    if(gid>=out_len)return; ulong base=reduced_offset(gid,d,s,r,axis,off), n=d[axis]; \
    /* A long line takes several dispatches, each resuming from `out`. */ \
    ACC acc=resume?TO_ACC(out[gid]):ACC(op==4); for(ulong i=0;i<n;i++){ACC v=TO_ACC(x[base+i*s[axis]]); \
      if(op<2)acc+=v;else if(op==4)acc=MUL(acc,v);else if(i==0&&!resume)acc=v;else if(value_nan(acc)||value_nan(v))acc=acc+v;else if(op==2)acc=acc>=v?acc:v;else acc=acc<=v?acc:v;} \
    if(op==1)acc/=ACC(n); out[gid]=FROM_ACC(acc); \
} \
kernel void arg_reduce_##NAME( \
    device const TYPE* x [[buffer(0)]], device long* out [[buffer(1)]], \
    constant ulong* d [[buffer(2)]], constant ulong* s [[buffer(3)]], \
    constant uint& r [[buffer(4)]], constant ulong& off [[buffer(5)]], \
    constant ulong& out_len [[buffer(6)]], constant uint& axis [[buffer(7)]], \
    constant uint& op [[buffer(8)]], constant ulong* part [[buffer(9)]], uint gid [[thread_position_in_grid]]) { \
    /* Looks at positions part[0] to part[1], from the best one before them. That \
       is only used as such a position, whatever is in `out` if the command buffer \
       that should have written it failed. */ \
    if(gid>=out_len)return; ulong base=reduced_offset(gid,d,s,r,axis,off),best=part[0]?min(ulong(out[gid]),part[0]-1):0; \
    TYPE bv=x[base+best*s[axis]]; for(ulong i=part[0];i<part[1];i++){TYPE v=x[base+i*s[axis]]; \
      /* A NaN outranks every number for argmax AND argmin, so the selected \
         index always agrees with what max/min report; the first NaN wins. */ \
      bool better=value_nan(bv)?false:(value_nan(v)?true:(op==0?v>bv:v<bv)); \
      if(better){bv=v;best=i;}} out[gid]=long(best); \
} \
kernel void matmul_##NAME( \
    device const TYPE* lhs [[buffer(0)]], device const TYPE* rhs [[buffer(1)]], device TYPE* out [[buffer(2)]], \
    constant ulong* bd [[buffer(3)]], constant ulong* lbs [[buffer(4)]], constant ulong* rbs [[buffer(5)]], \
    constant uint& br [[buffer(6)]], constant ulong* p [[buffer(7)]], constant ulong& len [[buffer(8)]], \
    constant uint& resume [[buffer(9)]], uint gid [[thread_position_in_grid]]) { \
    /* A deep product takes several dispatches, each adding on to `out`. */ \
    if(gid>=len)return; ulong m=p[0],k=p[1],n=p[2],lo=p[3],ro=p[4]; uint rest=gid; ulong col=take_coord(rest,n),row=take_coord(rest,m),li=lo,ri=ro; \
    for(uint a=br;a>0;--a){ulong c=take_coord(rest,bd[a-1]);li+=c*lbs[a-1];ri+=c*rbs[a-1];} \
    ACC acc=resume?TO_ACC(out[gid]):ACC(0); for(ulong q=0;q<k;q++)acc+=TO_ACC(lhs[li+row*p[5]+q*p[6]])*TO_ACC(rhs[ri+q*p[7]+col*p[8]]); \
    out[gid]=FROM_ACC(acc); \
}

#define IDENTITY_F32(x) float(x)
#define IDENTITY_I64(x) long(x)
#define FROM_F16(x) half(x)
#define FROM_F32(x) float(x)
#define FROM_I64(x) long(x)
#define NORMAL_ADD(a,b) ((a)+(b))
#define NORMAL_SUB(a,b) ((a)-(b))
#define NORMAL_MUL(a,b) ((a)*(b))
#define FLOAT_DIV(a,b) ((a)/(b))
#define LONG_LOW as_type<long>(0x8000000000000000UL)
#define WRAP_ADD(a,b) as_type<long>(as_type<ulong>(a)+as_type<ulong>(b))
#define WRAP_SUB(a,b) as_type<long>(as_type<ulong>(a)-as_type<ulong>(b))
#define WRAP_MUL(a,b) as_type<long>(as_type<ulong>(a)*as_type<ulong>(b))
#define INT_DIV(a,b) ((b)==0?0:((a)==LONG_LOW&&(b)==-1?LONG_LOW:(a)/(b)))
NUMERIC_KERNELS(half, float, f16, IDENTITY_F32, FROM_F16, NORMAL_ADD, NORMAL_SUB, NORMAL_MUL, FLOAT_DIV)
NUMERIC_KERNELS(float, float, f32, IDENTITY_F32, FROM_F32, NORMAL_ADD, NORMAL_SUB, NORMAL_MUL, FLOAT_DIV)
NUMERIC_KERNELS(long, long, i64, IDENTITY_I64, FROM_I64, WRAP_ADD, WRAP_SUB, WRAP_MUL, INT_DIV)

// The blocked matmul for GPUs without simdgroup matrices: each 16x16 threadgroup
// shares one tile of either operand at a time.
#define MATMUL_TILE 16
#define TILED_MATMUL(TYPE, NAME, FROM_ACC) \
kernel void matmul_tiled_##NAME( \
    device const TYPE* lhs [[buffer(0)]], device const TYPE* rhs [[buffer(1)]], device TYPE* out [[buffer(2)]], \
    constant ulong* bd [[buffer(3)]], constant ulong* lbs [[buffer(4)]], constant ulong* rbs [[buffer(5)]], \
    constant uint& br [[buffer(6)]], constant ulong* p [[buffer(7)]], constant uint& resume [[buffer(9)]], \
    uint3 group [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]]) { \
    threadgroup float lhs_tile[MATMUL_TILE * MATMUL_TILE]; \
    threadgroup float rhs_tile[MATMUL_TILE * MATMUL_TILE]; \
    ulong m=p[0],k=p[1],n=p[2],row=ulong(group.y)*MATMUL_TILE+tid.y,col=ulong(group.x)*MATMUL_TILE+tid.x; \
    ulong li=p[3],ri=p[4]; uint rest=group.z; \
    for(uint a=br;a>0;--a){ulong c=take_coord(rest,bd[a-1]);li+=c*lbs[a-1];ri+=c*rbs[a-1];} \
    float acc=resume&&row<m&&col<n?float(out[(group.z*m+row)*n+col]):0.0f; \
    for(ulong tile=0;tile<k;tile+=MATMUL_TILE){ \
        ulong lq=tile+tid.x,rq=tile+tid.y; \
        lhs_tile[tid.y*MATMUL_TILE+tid.x]=(row<m&&lq<k)?float(lhs[li+row*p[5]+lq*p[6]]):0.0f; \
        rhs_tile[tid.y*MATMUL_TILE+tid.x]=(rq<k&&col<n)?float(rhs[ri+rq*p[7]+col*p[8]]):0.0f; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for(uint q=0;q<MATMUL_TILE;++q) acc+=lhs_tile[tid.y*MATMUL_TILE+q]*rhs_tile[q*MATMUL_TILE+tid.x]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if(row<m&&col<n)out[(group.z*m+row)*n+col]=FROM_ACC(acc); \
}
TILED_MATMUL(half, f16, FROM_F16)
TILED_MATMUL(float, f32, FROM_F32)

// Blocked matmul over 8x8 simdgroup matrices. A threadgroup owns one
// GEMM_BLOCK-square tile of the output, split between four simdgroups of 2x2
// matrices each. Its threads pack GEMM_DEPTH columns of `lhs` and rows of `rhs`
// at a time, which is where strides, transposes, F16 widening, and the ragged
// edges (packed as zeros) are dealt with; the multiply only sees dense floats.
#define GEMM_BLOCK 32
#define GEMM_DEPTH 16
#define GEMM_THREADS 128
// The body, given `m`, `k` and `n`. At depth `q` a thread packs `LHS(i)`, the
// element of `lhs` in row `row + ar` and column `q + ac + i`, and `RHS(i)`, that
// of `rhs` in row `q + bq` and column `col + bc + i`. `BEGIN` and `END` run
// around that for whatever the four elements share. With `RESUME` the product is
// added on to `out`.
#define GEMM_BODY(FROM_ACC, RESUME, SETUP, BEGIN, LHS, RHS, END) \
    threadgroup float a[GEMM_BLOCK * GEMM_DEPTH]; \
    threadgroup float b[GEMM_DEPTH * GEMM_BLOCK]; \
    threadgroup float c[GEMM_BLOCK * GEMM_BLOCK]; \
    uint row = group.y * GEMM_BLOCK, col = group.x * GEMM_BLOCK; \
    /* Each thread packs four neighbouring elements of either operand. */ \
    uint ar = tid / (GEMM_DEPTH / 4), ac = tid % (GEMM_DEPTH / 4) * 4; \
    uint bq = tid / (GEMM_BLOCK / 4), bc = tid % (GEMM_BLOCK / 4) * 4; \
    SETUP \
    uint sr = sg / 2 * 16, sc = sg % 2 * 16; \
    /* Each simdgroup owns a 16x16 quarter of the tile, eight elements per lane. */ \
    uint r = sr + lane / 2; ulong base = (ulong(group.z) * m + row + r) * n + col; \
    simdgroup_float8x8 acc[2][2]; \
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    if (RESUME) { \
        for (uint i = 0; i < 8; ++i) { \
            uint at = sc + lane % 2 * 8 + i; \
            c[r * GEMM_BLOCK + at] = row + r < m && col + at < n ? float(out[base + at]) : 0.0f; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) \
            simdgroup_load(acc[i][j], c + (sr + i * 8) * GEMM_BLOCK + sc + j * 8, GEMM_BLOCK); \
    } \
    for (uint q = 0; q < k; q += GEMM_DEPTH) { \
        BEGIN \
        for (uint i = 0; i < 4; ++i) { \
            a[ar * GEMM_DEPTH + ac + i] = row + ar < m && q + ac + i < k ? float(LHS(i)) : 0.0f; \
            b[bq * GEMM_BLOCK + bc + i] = q + bq < k && col + bc + i < n ? float(RHS(i)) : 0.0f; \
        } \
        END \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint d = 0; d < GEMM_DEPTH; d += 8) { \
            simdgroup_float8x8 left[2], right[2]; \
            for (uint i = 0; i < 2; ++i) { \
                simdgroup_load(left[i], a + (sr + i * 8) * GEMM_DEPTH + d, GEMM_DEPTH); \
                simdgroup_load(right[i], b + d * GEMM_BLOCK + sc + i * 8, GEMM_BLOCK); \
            } \
            for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) \
                simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) \
        simdgroup_store(acc[i][j], c + (sr + i * 8) * GEMM_BLOCK + sc + j * 8, GEMM_BLOCK); \
    simdgroup_barrier(mem_flags::mem_threadgroup); \
    if (row + r < m) for (uint i = 0; i < 8; ++i) { \
        uint at = sc + lane % 2 * 8 + i; \
        if (col + at < n) out[base + at] = FROM_ACC(c[r * GEMM_BLOCK + at]); \
    }

#define MATMUL_SETUP \
    ulong li = p[3], ri = p[4]; uint rest = group.z; \
    for (uint x = br; x > 0; --x) { ulong at = take_coord(rest, bd[x - 1]); li += at * lbs[x - 1]; ri += at * rbs[x - 1]; } \
    auto lrow = lhs + li + (row + ar) * p[5]; \
    auto rcol = rhs + ri + (col + bc) * p[8];
#define MATMUL_LHS(i) lrow[(q + ac + (i)) * p[6]]
#define MATMUL_RHS(i) rcol[(q + bq) * p[7] + (i) * p[8]]
#define GEMM_KERNEL(TYPE, NAME, FROM_ACC) \
kernel void gemm_##NAME( \
    device const TYPE* lhs [[buffer(0)]], device const TYPE* rhs [[buffer(1)]], device TYPE* out [[buffer(2)]], \
    constant ulong* bd [[buffer(3)]], constant ulong* lbs [[buffer(4)]], constant ulong* rbs [[buffer(5)]], \
    constant uint& br [[buffer(6)]], constant ulong* p [[buffer(7)]], constant uint& resume [[buffer(9)]], \
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    uint m = uint(p[0]), k = uint(p[1]), n = uint(p[2]); \
    GEMM_BODY(FROM_ACC, resume, MATMUL_SETUP, , MATMUL_LHS, MATMUL_RHS, ) \
}
GEMM_KERNEL(half, f16, FROM_F16)
GEMM_KERNEL(float, f32, FROM_F32)

// Convolution and both of its gradients as the same product, with `rhs` unfolded
// while it is packed rather than into a buffer of its own. See `ConvProduct` in
// mod.rs for the three products.
//
// A row of the unfolded matrix is `(outer, y, x)` on `depth_grid`, a column
// `(outer, y, x)` on `col_grid`, and together they read
// `(origin + y * depth_step + y' * col_step) / divisor` of the image, or zero if
// that is outside or not whole.
//
// This is the hot path, so everything past the first few pointers is 32-bit, and
// the coordinates of `q` are carried from one depth to the next, not divided out.
struct ConvProduct {
    ulong lhs_offset, rhs_offset, rhs_batch;
    uint lhs_row, lhs_outer, rhs_depth, rhs_col, rhs_y, rhs_x;
    uint m, k, n, split;
    uint depth_grid[2], col_grid[2];
    int depth_step[2], col_step[2], origin[2], size[2], divisor[2];
};
#define CONV_SETUP \
    uint high = p.depth_grid[0], wide = p.depth_grid[1], area = high * wide; \
    auto lrow = lhs + p.lhs_offset + (row + ar) * p.lhs_row; \
    auto image = rhs + p.rhs_offset + group.z * p.rhs_batch; \
    bool strided = p.divisor[0] != 1 || p.divisor[1] != 1; \
    int4 col_y, col_x; uint4 col_at; \
    for (uint i = 0; i < 4; ++i) { \
        uint at = col + bc + i, outer = at / (p.col_grid[0] * p.col_grid[1]), rest = at - outer * (p.col_grid[0] * p.col_grid[1]); \
        col_y[i] = p.origin[0] + int(rest / p.col_grid[1]) * p.col_step[0]; \
        col_x[i] = p.origin[1] + int(rest % p.col_grid[1]) * p.col_step[1]; \
        col_at[i] = outer * p.rhs_col; \
    } \
    uint4 lhs_tap = first + ac + uint4(0, 1, 2, 3), lhs_outer = lhs_tap / area; lhs_tap -= lhs_outer * area; \
    uint rhs_at = first + bq, rhs_outer = rhs_at / area, rhs_h = rhs_at % area / wide, rhs_w = rhs_at % area % wide; \
    uint more_outer = GEMM_DEPTH / area, more_tap = GEMM_DEPTH % area, more_h = more_tap / wide, more_w = more_tap % wide;
#define CONV_BEGIN \
    int4 y = col_y + int(rhs_h) * p.depth_step[0], x = col_x + int(rhs_w) * p.depth_step[1]; \
    bool4 inside = true; \
    if (strided) { \
        inside = y >= 0 && x >= 0 && y % p.divisor[0] == 0 && x % p.divisor[1] == 0; \
        y /= p.divisor[0]; x /= p.divisor[1]; \
    } \
    inside = inside && uint4(y) < uint(p.size[0]) && uint4(x) < uint(p.size[1]); \
    uint4 from = select(uint4(0), rhs_outer * p.rhs_depth + col_at + uint4(y) * p.rhs_y + uint4(x) * p.rhs_x, inside);
#define CONV_LHS(i) lrow[lhs_outer[i] * p.lhs_outer + lhs_tap[i]]
#define CONV_RHS(i) (inside[i] ? image[from[i]] : 0)
#define CONV_END \
    lhs_tap += more_tap; bool4 lhs_wraps = lhs_tap >= area; \
    lhs_tap -= select(uint4(0), uint4(area), lhs_wraps); lhs_outer += more_outer + uint4(lhs_wraps); \
    rhs_w += more_w; bool w_wraps = rhs_w >= wide; rhs_w -= w_wraps ? wide : 0; \
    rhs_h += more_h + uint(w_wraps); bool h_wraps = rhs_h >= high; rhs_h -= h_wraps ? high : 0; \
    rhs_outer += more_outer + uint(h_wraps);
#define CONV_GEMM_KERNEL(TYPE, OUT, NAME, FROM_ACC) \
kernel void conv_gemm_##NAME( \
    device const TYPE* lhs [[buffer(0)]], device const TYPE* rhs [[buffer(1)]], device OUT* out [[buffer(2)]], \
    constant ConvProduct& p [[buffer(3)]], \
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    uint m = p.m, n = p.n, first = group.z * p.split, k = p.split ? min(p.split, p.k - first) : p.k; \
    GEMM_BODY(FROM_ACC, false, CONV_SETUP, CONV_BEGIN, CONV_LHS, CONV_RHS, CONV_END) \
}
CONV_GEMM_KERNEL(half, half, f16, FROM_F16)
CONV_GEMM_KERNEL(float, float, f32, FROM_F32)
CONV_GEMM_KERNEL(half, float, f16_to_f32, FROM_F32)

kernel void compare_bool(
    device const uchar* lhs [[buffer(0)]], device const uchar* rhs [[buffer(1)]],
    device uchar* out [[buffer(2)]], constant ulong* ld [[buffer(3)]],
    constant ulong* ls [[buffer(4)]], constant uint& lr [[buffer(5)]],
    constant ulong& lo [[buffer(6)]], constant ulong* rd [[buffer(7)]],
    constant ulong* rs [[buffer(8)]], constant uint& rr [[buffer(9)]],
    constant ulong& ro [[buffer(10)]], constant ulong& len [[buffer(11)]],
    constant uint& op [[buffer(12)]], constant uint& contiguous [[buffer(13)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= len) return;
    uchar a=lhs[contiguous ? gid : view_offset(gid,ld,ls,lr,lo)], b=rhs[contiguous ? gid : view_offset(gid,rd,rs,rr,ro)];
    bool v; switch(op){case 0:v=a==b;break;case 1:v=a!=b;break;case 2:v=a<b;break;
      case 3:v=a<=b;break;case 4:v=a>b;break;default:v=a>=b;} out[gid]=uchar(v);
}

// Single-precision fdlibm rational forms on the cancellation-sensitive core;
// the asymptotic branch is only used once GELU is already in its rounded tail.
static float erf_accurate(float x) {
    float ax = fabs(x), value;
    if (ax < 0.84375f) {
        float z = ax * ax;
        float r = 0.1283791671f + z * (-0.3250421073f + z * (-0.0284817498f
            + z * (-0.0057702702f + z * -0.0000237630f)));
        float s = 1.0f + z * (0.3979172111f + z * (0.0650222525f
            + z * (0.0050813062f + z * (0.0001324947f + z * -0.0000039602f))));
        value = ax + ax * (r / s);
    } else if (ax < 1.25f) {
        float z = ax - 1.0f;
        float p = -0.0023621186f + z * (0.4148561060f + z * (-0.3722078800f
            + z * (0.3183466196f + z * (-0.1108946949f
            + z * (0.0354783051f + z * -0.0021663755f)))));
        float q = 1.0f + z * (0.1064208820f + z * (0.5403979421f
            + z * (0.0718286559f + z * (0.1261712164f
            + z * (0.0136370836f + z * 0.0119845001f)))));
        value = 0.8450629115f + p / q;
    } else {
        float t = 1.0f / (1.0f + 0.5f * ax);
        float tau = t * exp(-ax * ax - 1.26551223f + t * (1.00002368f
            + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f
            + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f
            + t * (-0.82215223f + t * 0.17087277f)))))))));
        value = 1.0f - tau;
    }
    return copysign(value, x);
}

// exp(x) - 1 and ln(1 + x), which MSL has not. Where the plain forms cancel,
// series in Horner form, whose terms fast math has no reason to regroup.
static float expm1_accurate(float x) {
    if (!(fabs(x) < 0.4f)) return exp(x) - 1.0f;
    float tail = 1.0f/2 + x * (1.0f/6 + x * (1.0f/24 + x * (1.0f/120
        + x * (1.0f/720 + x * (1.0f/5040 + x * (1.0f/40320))))));
    // The sum loses the sign of a negative zero.
    return select(x + x * x * tail, x, x == 0.0f);
}
static float log1p_accurate(float x) {
    if (!(fabs(x) < 0.3f)) return log(1.0f + x);
    // 2·atanh(s), with 2s = x - s·x.
    float s = x / (2.0f + x), z = s * s;
    float tail = z * (2.0f/3 + z * (2.0f/5 + z * (2.0f/7 + z * (2.0f/9 + z * (2.0f/11)))));
    return x - s * (x - tail);
}

#define FLOAT_UNARY(TYPE, NAME, FROM) \
kernel void unary_##NAME(device const TYPE* x [[buffer(0)]],device TYPE* out [[buffer(1)]], \
 constant ulong* d [[buffer(2)]],constant ulong* s [[buffer(3)]],constant uint& r [[buffer(4)]], \
 constant ulong& off [[buffer(5)]],constant ulong& len [[buffer(6)]],constant uint& op [[buffer(7)]],constant uint& contiguous [[buffer(8)]],uint gid [[thread_position_in_grid]]){ \
 /* relu propagates NaN: max() would return the non-NaN operand and quietly \
    turn a diverged activation back into 0. */ \
 if(gid>=len)return;float v=float(x[contiguous ? gid : view_offset(gid,d,s,r,off)]),z;switch(op){case 0:z=isnan(v)?v:max(v,0.0f);break; \
 case 1:z=0.5f*v*(1.0f+erf_accurate(v*0.7071067811865475f));break;case 2:z=exp(v);break;case 3:z=log(v);break; \
 /* MSL's tanh evaluates its positive branch as (exp(2x)-1)/(exp(2x)+1), so it
    breaks well before infinity: exp(2x) loses precision and then overflows,
    giving 0 for x in [43.75, 44.25] and NaN from 44.5 up, where the CPU
    reference (and PyTorch) saturate to 1. A silently wrong finite 0 from a
    saturating activation is the worse half of that.
    Native tanh also rounds tanh(9) up to 1 on current Apple GPUs, while the
    f32 CPU result is the preceding representable value. In [9, 10), evaluate
    the stable positive identity 1-2/(exp(2x)+1) explicitly; below 9 the native
    function agrees with the CPU, and at 10 saturation is exact in f32.
    Evaluating on |x| and restoring the sign uses that tanh is odd, which also
    repairs tanh(-0). fabs(NaN) is NaN and both comparisons are false, so NaN
    still reaches native tanh and propagates. */ \
 case 4:z=sqrt(v);break;case 5:{float a=fabs(v);float t=a>=10.0f?1.0f:(a>=9.0f?1.0f-2.0f/(exp(2.0f*a)+1.0f):tanh(a));z=copysign(t,v);}break;case 6:z=1.0f/(1.0f+exp(-v));break;case 7:z=-v;break;case 8:z=fabs(v);break; \
 case 9:z=isnan(v)?v:float(v>0.0f)-float(v<0.0f);break;case 10:z=1.0f/v;break;case 11:z=floor(v);break;case 12:z=ceil(v);break; \
 /* rint rounds ties to even; MSL's round() goes away from zero. */ \
 case 13:z=rint(v);break;case 15:z=expm1_accurate(v);break;case 16:z=log1p_accurate(v);break; \
 case 17:z=precise::sin(v);break;case 18:z=precise::cos(v);break;default:z=isnan(v)?v:erf_accurate(v);}out[gid]=FROM(z);}
FLOAT_UNARY(half,f16,FROM_F16)
FLOAT_UNARY(float,f32,FROM_F32)

kernel void unary_i64(device const long* x [[buffer(0)]],device long* out [[buffer(1)]],
 constant ulong* d [[buffer(2)]],constant ulong* s [[buffer(3)]],constant uint& r [[buffer(4)]],
 constant ulong& off [[buffer(5)]],constant ulong& len [[buffer(6)]],constant uint& op [[buffer(7)]],constant uint& contiguous [[buffer(8)]],uint gid [[thread_position_in_grid]]){
 if(gid>=len)return;long v=x[contiguous ? gid : view_offset(gid,d,s,r,off)];long neg=as_type<long>(0UL-as_type<ulong>(v));out[gid]=op==7?neg:(v<0?neg:v);
}

#define SELECT_KERNELS(TYPE, NAME, FROM, FILL) \
kernel void where_##NAME(device const uchar* c [[buffer(0)]],device const TYPE* t [[buffer(1)]],device const TYPE* f [[buffer(2)]],device TYPE* out [[buffer(3)]], \
 constant ulong* cd [[buffer(4)]],constant ulong* cs [[buffer(5)]],constant uint& cr [[buffer(6)]],constant ulong& co [[buffer(7)]], \
 constant ulong* td [[buffer(8)]],constant ulong* ts [[buffer(9)]],constant uint& tr [[buffer(10)]],constant ulong& to [[buffer(11)]], \
 constant ulong* fd [[buffer(12)]],constant ulong* fs [[buffer(13)]],constant uint& fr [[buffer(14)]],constant ulong& fo [[buffer(15)]], \
 constant ulong& len [[buffer(16)]],constant uint& contiguous [[buffer(17)]],uint gid [[thread_position_in_grid]]){if(gid<len)out[gid]=c[contiguous ? gid : view_offset(gid,cd,cs,cr,co)]?t[contiguous ? gid : view_offset(gid,td,ts,tr,to)]:f[contiguous ? gid : view_offset(gid,fd,fs,fr,fo)];} \
kernel void masked_##NAME(device const TYPE* x [[buffer(0)]],device const uchar* m [[buffer(1)]],device TYPE* out [[buffer(2)]], \
 constant ulong* xd [[buffer(3)]],constant ulong* xs [[buffer(4)]],constant uint& xr [[buffer(5)]],constant ulong& xo [[buffer(6)]], \
 constant ulong* md [[buffer(7)]],constant ulong* ms [[buffer(8)]],constant uint& mr [[buffer(9)]],constant ulong& mo [[buffer(10)]], \
 constant ulong& len [[buffer(11)]],constant FILL& fill [[buffer(12)]],constant uint& contiguous [[buffer(13)]],uint gid [[thread_position_in_grid]]){if(gid<len)out[gid]=m[contiguous ? gid : view_offset(gid,md,ms,mr,mo)]?FROM(fill):x[contiguous ? gid : view_offset(gid,xd,xs,xr,xo)];}
SELECT_KERNELS(half,f16,FROM_F16,float)
SELECT_KERNELS(float,f32,FROM_F32,float)
SELECT_KERNELS(long,i64,FROM_I64,long)
SELECT_KERNELS(uchar,bool,uchar,float)

#define CAST_KERNEL(FROM, TO, FN, TN, EXPR) \
kernel void cast_##FN##_to_##TN(device const FROM* x [[buffer(0)]],device TO* out [[buffer(1)]], \
 constant ulong* d [[buffer(2)]],constant ulong* s [[buffer(3)]],constant uint& r [[buffer(4)]],constant ulong& off [[buffer(5)]], \
 constant ulong& len [[buffer(6)]],constant uint& contiguous [[buffer(7)]],uint gid [[thread_position_in_grid]]){if(gid<len){FROM v=x[contiguous ? gid : view_offset(gid,d,s,r,off)];out[gid]=(EXPR);}}
static long float_to_i64(float value) {
    if (isnan(value)) return 0;
    // f32 cannot represent i64::MAX. 2^63 is the first source value at or
    // above it, while -2^63 is exactly representable.
    if (value >= 0x1p63f) return as_type<long>(0x7fffffffffffffffUL);
    if (value <= -0x1p63f) return as_type<long>(0x8000000000000000UL);
    return long(value);
}
CAST_KERNEL(half,float,f16,f32,float(v))
CAST_KERNEL(float,half,f32,f16,half(v))
CAST_KERNEL(half,long,f16,i64,float_to_i64(float(v)))
CAST_KERNEL(long,half,i64,f16,half(v))
CAST_KERNEL(float,long,f32,i64,float_to_i64(v))
CAST_KERNEL(long,float,i64,f32,float(v))
CAST_KERNEL(half,uchar,f16,bool,uchar(v!=half(0)))
CAST_KERNEL(uchar,half,bool,f16,half(v!=0))
CAST_KERNEL(float,uchar,f32,bool,uchar(v!=0.0f))
CAST_KERNEL(uchar,float,bool,f32,float(v!=0))
CAST_KERNEL(long,uchar,i64,bool,uchar(v!=0))
CAST_KERNEL(uchar,long,bool,i64,long(v!=0))

#define INDEX_KERNELS(TYPE, NAME) \
kernel void index_select_##NAME(device const TYPE* x [[buffer(0)]],device const long* idx [[buffer(1)]],device TYPE* out [[buffer(2)]], \
 constant ulong* xd [[buffer(3)]],constant ulong* xs [[buffer(4)]],constant uint& xr [[buffer(5)]],constant ulong& xo [[buffer(6)]], \
 constant ulong* id [[buffer(7)]],constant ulong* is [[buffer(8)]],constant uint& ir [[buffer(9)]],constant ulong& io [[buffer(10)]], \
 constant ulong* od [[buffer(11)]],constant uint& axis [[buffer(12)]],constant ulong& len [[buffer(13)]],uint gid [[thread_position_in_grid]]){ \
 if(gid>=len)return;long raw=idx[view_offset(logical_coord(gid,od,xr,axis),id,is,ir,io)];if(raw<0||ulong(raw)>=xd[axis]){out[gid]=TYPE(0);return;}ulong pick=ulong(raw);ulong base=xo; \
 for(uint a=0;a<xr;a++){ulong c=logical_coord(gid,od,xr,a);base+=(a==axis?pick:c)*xs[a];}out[gid]=x[base];} \
kernel void gather_##NAME(device const TYPE* x [[buffer(0)]],device const long* idx [[buffer(1)]],device TYPE* out [[buffer(2)]], \
 constant ulong* xd [[buffer(3)]],constant ulong* xs [[buffer(4)]],constant uint& xr [[buffer(5)]],constant ulong& xo [[buffer(6)]], \
 constant ulong* id [[buffer(7)]],constant ulong* is [[buffer(8)]],constant uint& ir [[buffer(9)]],constant ulong& io [[buffer(10)]], \
 constant uint& axis [[buffer(11)]],constant ulong& len [[buffer(12)]],uint gid [[thread_position_in_grid]]){if(gid>=len)return;long raw=idx[view_offset(gid,id,is,ir,io)];if(raw<0||ulong(raw)>=xd[axis]){out[gid]=TYPE(0);return;}ulong pick=ulong(raw),base=xo; \
 for(uint a=0;a<xr;a++){ulong c=logical_coord(gid,id,ir,a);base+=(a==axis?pick:c)*xs[a];}out[gid]=x[base];}
INDEX_KERNELS(half,f16)
INDEX_KERNELS(float,f32)
INDEX_KERNELS(long,i64)

#define CONTIGUOUS_INDEX_KERNELS(TYPE, NAME) \
kernel void index_select_axis0_##NAME(device const TYPE* x [[buffer(0)]],device const long* idx [[buffer(1)]],device TYPE* out [[buffer(2)]],constant ulong& len [[buffer(3)]],constant ulong& inner [[buffer(4)]],constant ulong& rows [[buffer(5)]],uint gid [[thread_position_in_grid]]){if(gid<len){uint q=gid,c=take_coord(q,inner);ulong pick=ulong(idx[q]);out[gid]=pick<rows?x[pick*inner+c]:TYPE(0);}} \
kernel void gather_last_##NAME(device const TYPE* x [[buffer(0)]],device const long* idx [[buffer(1)]],device TYPE* out [[buffer(2)]],constant ulong& len [[buffer(3)]],constant ulong& classes [[buffer(4)]],constant ulong& picks [[buffer(5)]],uint gid [[thread_position_in_grid]]){if(gid<len){uint row=gid;take_coord(row,picks);ulong pick=ulong(idx[gid]);out[gid]=pick<classes?x[row*classes+pick]:TYPE(0);}}
CONTIGUOUS_INDEX_KERNELS(half,f16)
CONTIGUOUS_INDEX_KERNELS(float,f32)
CONTIGUOUS_INDEX_KERNELS(long,i64)
CONTIGUOUS_INDEX_KERNELS(uchar,bool)

// Relaxed accumulation into a shared slot. Threads naming the same slot commute
// up to float rounding, which is all `index_add`/`scatter_add` need.
#if __METAL_VERSION__ >= 300
typedef atomic_float atomic_f32_slot;
static void accumulate(device atomic_float* slot, float value) {
    atomic_fetch_add_explicit(slot, value, memory_order_relaxed);
}
#else
typedef atomic_uint atomic_f32_slot;
static void accumulate(device atomic_uint* slot, float value) {
    uint seen = atomic_load_explicit(slot, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(slot, &seen,
        as_type<uint>(as_type<float>(seen) + value), memory_order_relaxed, memory_order_relaxed)) {}
}
#endif
struct atomic_i64_slot { atomic_uint low, high; };
// There is no 64-bit atomic add. Each wrap of the low word is seen by exactly
// one thread, so carrying it into the high word leaves the exact wrapped sum.
static void accumulate(device atomic_i64_slot* slot, long value) {
    uint low = uint(value), high = uint(as_type<ulong>(value) >> 32);
    uint seen = atomic_fetch_add_explicit(&slot->low, low, memory_order_relaxed);
    high += uint(seen + low < low);
    if (high != 0) atomic_fetch_add_explicit(&slot->high, high, memory_order_relaxed);
}

struct ScatterParams { ulong idx_offset, src_offset, bound, len; uint rank, axis; };

// One thread per *source* element: `out` already holds the values being added
// to. `index_add` and `scatter_add` differ only in the index strides: a 1-D
// index has stride 0 on every axis but the one it addresses. `dims` is the
// index grid, which `src` may exceed.
#define SCATTER_ADD_KERNEL(TYPE, SLOT, NAME) \
kernel void scatter_add_##NAME(device const long* idx [[buffer(0)]], device const TYPE* src [[buffer(1)]], \
    device SLOT* out [[buffer(2)]], constant ulong* dims [[buffer(3)]], constant ulong* idx_strides [[buffer(4)]], \
    constant ulong* src_strides [[buffer(5)]], constant ulong* out_strides [[buffer(6)]], \
    constant ScatterParams& p [[buffer(7)]], uint gid [[thread_position_in_grid]]) { \
    if (gid >= p.len) return; \
    uint rest = gid; ulong at = p.idx_offset, from = p.src_offset, to = 0; \
    for (uint a = p.rank; a > 0; --a) { \
        ulong c = take_coord(rest, dims[a - 1]); \
        at += c * idx_strides[a - 1]; from += c * src_strides[a - 1]; \
        if (a - 1 != p.axis) to += c * out_strides[a - 1]; \
    } \
    long pick = idx[at]; \
    if (pick < 0 || ulong(pick) >= p.bound) return; \
    accumulate(&out[to + ulong(pick) * out_strides[p.axis]], src[from]); \
}
SCATTER_ADD_KERNEL(half, atomic_f32_slot, f16)
SCATTER_ADD_KERNEL(float, atomic_f32_slot, f32)
SCATTER_ADD_KERNEL(long, atomic_i64_slot, i64)

kernel void index_select_bool(device const uchar* x [[buffer(0)]],device const long* idx [[buffer(1)]],device uchar* out [[buffer(2)]],
 constant ulong* xd [[buffer(3)]],constant ulong* xs [[buffer(4)]],constant uint& xr [[buffer(5)]],constant ulong& xo [[buffer(6)]],
 constant ulong* id [[buffer(7)]],constant ulong* is [[buffer(8)]],constant uint& ir [[buffer(9)]],constant ulong& io [[buffer(10)]],
 constant ulong* od [[buffer(11)]],constant uint& axis [[buffer(12)]],constant ulong& len [[buffer(13)]],uint gid [[thread_position_in_grid]]){
 if(gid>=len)return;long raw=idx[view_offset(logical_coord(gid,od,xr,axis),id,is,ir,io)];if(raw<0||ulong(raw)>=xd[axis]){out[gid]=0;return;}ulong pick=ulong(raw),base=xo;
 for(uint a=0;a<xr;a++){ulong c=logical_coord(gid,od,xr,a);base+=(a==axis?pick:c)*xs[a];}out[gid]=x[base];}
kernel void gather_bool(device const uchar* x [[buffer(0)]],device const long* idx [[buffer(1)]],device uchar* out [[buffer(2)]],
 constant ulong* xd [[buffer(3)]],constant ulong* xs [[buffer(4)]],constant uint& xr [[buffer(5)]],constant ulong& xo [[buffer(6)]],
 constant ulong* id [[buffer(7)]],constant ulong* is [[buffer(8)]],constant uint& ir [[buffer(9)]],constant ulong& io [[buffer(10)]],
 constant uint& axis [[buffer(11)]],constant ulong& len [[buffer(12)]],uint gid [[thread_position_in_grid]]){if(gid>=len)return;long raw=idx[view_offset(gid,id,is,ir,io)];if(raw<0||ulong(raw)>=xd[axis]){out[gid]=0;return;}ulong pick=ulong(raw),base=xo;
 for(uint a=0;a<xr;a++){ulong c=logical_coord(gid,id,ir,a);base+=(a==axis?pick:c)*xs[a];}out[gid]=x[base];}

// One pass of a bottom-up merge sort over positions along `axis`: sorted runs
// of `width` become sorted runs of twice that. Every element finds its own rank
// in the sibling run by binary search, so a pass is one thread per element with
// no barriers and any axis length. Ties keep the left run first, which is what
// makes the sort stable. NaN orders above every number.
struct SortParams { ulong offset, stride; uint len, axis_len, out_stride, rank, axis, width, descending; };
// An integer that orders like the float with these bits. Comparing the floats
// themselves would tie every F32 subnormal with zero, which the GPU flushes.
static int float_sort_key(int bits) {
    int size = bits & 0x7fffffff;
    if (size > 0x7f800000) return 0x7fffffff;
    return bits < 0 ? -size : size;
}
#define F16_SORT_KEY(x) float_sort_key(as_type<int>(float(x)))
#define ARG_SORT_KERNEL(TYPE, KEY, NAME, TO_KEY) \
kernel void arg_sort_##NAME(device const TYPE* x [[buffer(0)]], device const long* from [[buffer(1)]], \
    device long* to [[buffer(2)]], constant ulong* dims [[buffer(3)]], constant ulong* strides [[buffer(4)]], \
    constant SortParams& p [[buffer(5)]], uint gid [[thread_position_in_grid]]) { \
    if (gid >= p.len) return; \
    uint rest = gid, pos = 0; ulong base = p.offset; \
    for (uint a = p.rank; a > 0; --a) { \
        uint c = take_coord(rest, dims[a - 1]); \
        if (a - 1 == p.axis) pos = c; else base += c * strides[a - 1]; \
    } \
    uint line = gid - pos * p.out_stride, n = p.axis_len; \
    uint start = pos & ~(2 * p.width - 1), mid = n - start < p.width ? n : start + p.width; \
    uint end = n - mid < p.width ? n : mid + p.width; \
    bool left = pos < mid; \
    uint lo = left ? mid : start, hi = left ? end : mid, first = lo; \
    /* The first pass has nothing to read yet: position i holds element i. Later \
       ones read positions, and keep to the axis whatever is there if the pass \
       before failed. */ \
    ulong last = n - 1; \
    long self = p.width == 1 ? long(pos) : long(min(ulong(from[line + pos * p.out_stride]), last)); \
    KEY key = TO_KEY(x[base + ulong(self) * p.stride]); \
    while (lo < hi) { \
        uint at = lo + (hi - lo) / 2; \
        long other = p.width == 1 ? long(at) : long(min(ulong(from[line + at * p.out_stride]), last)); \
        KEY value = TO_KEY(x[base + ulong(other) * p.stride]); \
        bool ahead = value == key ? !left : (value < key) != bool(p.descending); \
        if (ahead) lo = at + 1; else hi = at; \
    } \
    uint rank = left ? pos : pos - (mid - start); \
    to[line + (rank + lo - first) * p.out_stride] = self; \
}
ARG_SORT_KERNEL(half, int, f16, F16_SORT_KEY)
ARG_SORT_KERNEL(int, int, f32, float_sort_key)
ARG_SORT_KERNEL(long, long, i64, IDENTITY_I64)

struct ConvParams { ulong n, ci, h, w, co, kh, kw, oh, ow, sh, sw, ph, pw, dh, dw; };
static bool source_pos(ulong out,ulong window,ulong stride,ulong dilation,ulong pad,ulong size,thread ulong& pos){ulong raw=out*stride+window*dilation;if(raw<pad)return false;pos=raw-pad;return pos<size;}
// The inverse of `source_pos`: the one output position whose `window` tap reads
// input position `pos`, if any. A backward kernel that walks every output
// position and tests `source_pos(...)==pos` does `out_size` times the work of
// this, which at feature-map sizes is the whole cost of the pass.
static bool window_pos(ulong pos,ulong window,ulong stride,ulong dilation,ulong pad,ulong out_size,thread ulong& out){ulong shifted=pos+pad,tap=window*dilation;if(shifted<tap)return false;ulong rel=shifted-tap;if(rel%stride!=0)return false;out=rel/stride;return out<out_size;}
// The inclusive range of output positions whose (undilated) window covers input
// position `pos`, or false when no window does. A pooling backward kernel that
// instead visits all `out_size` positions and tests each for ownership does
// `out_size / (kernel/stride)` times the necessary work.
// `extent`, not `kernel`: `kernel` is a reserved function qualifier in MSL.
static bool window_range(ulong pos,ulong stride,ulong pad,ulong extent,ulong out_size,thread ulong& lo,thread ulong& hi){ulong shifted=pos+pad;hi=shifted/stride;if(hi>=out_size)hi=out_size-1;lo=0;if(shifted>=extent)lo=(shifted-extent+stride)/stride;return lo<=hi;}

// With `repair`, the convolution kernels only recompute the elements that are NaN.
#define CONV_KERNELS(TYPE, ACC, NAME, TO_ACC, FROM_ACC) \
kernel void conv2d_##NAME(device const TYPE* x [[buffer(0)]],device const TYPE* w [[buffer(1)]],device TYPE* out [[buffer(2)]],constant ulong* xs [[buffer(3)]],constant ulong& xo [[buffer(4)]],constant ulong* ws [[buffer(5)]],constant ulong& wo [[buffer(6)]],constant ConvParams& p [[buffer(7)]],constant ulong& len [[buffer(8)]],constant uint& repair [[buffer(9)]],uint gid [[thread_position_in_grid]]){if(gid>=len||(repair&&!value_nan(out[gid])))return;ulong ow=gid%p.ow,t=gid/p.ow,oh=t%p.oh;t/=p.oh;ulong oc=t%p.co,b=t/p.co;ACC acc=ACC(0);for(ulong ic=0;ic<p.ci;ic++)for(ulong kh=0;kh<p.kh;kh++){ulong ih;if(!source_pos(oh,kh,p.sh,p.dh,p.ph,p.h,ih))continue;for(ulong kw=0;kw<p.kw;kw++){ulong iw;if(source_pos(ow,kw,p.sw,p.dw,p.pw,p.w,iw))acc+=TO_ACC(x[xo+b*xs[0]+ic*xs[1]+ih*xs[2]+iw*xs[3]])*TO_ACC(w[wo+oc*ws[0]+ic*ws[1]+kh*ws[2]+kw*ws[3]]);}}out[gid]=FROM_ACC(acc);} \
kernel void pool_##NAME(device const TYPE* x [[buffer(0)]],device TYPE* out [[buffer(1)]],constant ulong* xs [[buffer(2)]],constant ulong& xo [[buffer(3)]],constant ConvParams& p [[buffer(4)]],constant ulong& len [[buffer(5)]],constant uint& op [[buffer(6)]],uint gid [[thread_position_in_grid]]){if(gid>=len)return;ulong ow=gid%p.ow,t=gid/p.ow,oh=t%p.oh;t/=p.oh;ulong c=t%p.ci,b=t/p.ci;ACC acc=ACC(0);bool first=true;for(ulong kh=0;kh<p.kh;kh++){ulong ih;if(!source_pos(oh,kh,p.sh,1,p.ph,p.h,ih))continue;for(ulong kw=0;kw<p.kw;kw++){ulong iw;if(!source_pos(ow,kw,p.sw,1,p.pw,p.w,iw))continue;ACC v=TO_ACC(x[xo+b*xs[0]+c*xs[1]+ih*xs[2]+iw*xs[3]]);if(op==0){if(first||(!value_nan(acc)&&(value_nan(v)||v>acc)))acc=v;}else acc+=v;first=false;}}if(op==1)acc/=ACC(p.kh*p.kw);out[gid]=FROM_ACC(acc);} \
kernel void conv_input_grad_##NAME(device const TYPE* g [[buffer(0)]],device const TYPE* w [[buffer(1)]],device TYPE* out [[buffer(2)]],constant ulong* gs [[buffer(3)]],constant ulong& go [[buffer(4)]],constant ulong* ws [[buffer(5)]],constant ulong& wo [[buffer(6)]],constant ConvParams& p [[buffer(7)]],constant ulong& len [[buffer(8)]],constant uint& repair [[buffer(9)]],uint gid [[thread_position_in_grid]]){if(gid>=len||(repair&&!value_nan(out[gid])))return;ulong iw=gid%p.w,t=gid/p.w,ih=t%p.h;t/=p.h;ulong ic=t%p.ci,b=t/p.ci;ACC acc=ACC(0);for(ulong kh=0;kh<p.kh;kh++){ulong oh;if(!window_pos(ih,kh,p.sh,p.dh,p.ph,p.oh,oh))continue;for(ulong kw=0;kw<p.kw;kw++){ulong ow;if(!window_pos(iw,kw,p.sw,p.dw,p.pw,p.ow,ow))continue;for(ulong oc=0;oc<p.co;oc++)acc+=TO_ACC(g[go+b*gs[0]+oc*gs[1]+oh*gs[2]+ow*gs[3]])*TO_ACC(w[wo+oc*ws[0]+ic*ws[1]+kh*ws[2]+kw*ws[3]]);}}out[gid]=FROM_ACC(acc);} \
kernel void conv_weight_grad_##NAME(device const TYPE* g [[buffer(0)]],device const TYPE* x [[buffer(1)]],device TYPE* out [[buffer(2)]],constant ulong* gs [[buffer(3)]],constant ulong& go [[buffer(4)]],constant ulong* xs [[buffer(5)]],constant ulong& xo [[buffer(6)]],constant ConvParams& p [[buffer(7)]],constant ulong& len [[buffer(8)]],constant uint& repair [[buffer(9)]],uint gid [[thread_position_in_grid]]){if(gid>=len||(repair&&!value_nan(out[gid])))return;ulong kw=gid%p.kw,t=gid/p.kw,kh=t%p.kh;t/=p.kh;ulong ic=t%p.ci,oc=t/p.ci;ACC acc=ACC(0);for(ulong b=0;b<p.n;b++)for(ulong oh=0;oh<p.oh;oh++){ulong ih;if(!source_pos(oh,kh,p.sh,p.dh,p.ph,p.h,ih))continue;for(ulong ow=0;ow<p.ow;ow++){ulong iw;if(source_pos(ow,kw,p.sw,p.dw,p.pw,p.w,iw))acc+=TO_ACC(g[go+b*gs[0]+oc*gs[1]+oh*gs[2]+ow*gs[3]])*TO_ACC(x[xo+b*xs[0]+ic*xs[1]+ih*xs[2]+iw*xs[3]]);}}out[gid]=FROM_ACC(acc);} \
kernel void pool_backward_##NAME(device const TYPE* g [[buffer(0)]],device const TYPE* x [[buffer(1)]],device TYPE* out [[buffer(2)]],constant ulong* gs [[buffer(3)]],constant ulong& go [[buffer(4)]],constant ulong* xs [[buffer(5)]],constant ulong& xo [[buffer(6)]],constant ConvParams& p [[buffer(7)]],constant ulong& len [[buffer(8)]],constant uint& op [[buffer(9)]],uint gid [[thread_position_in_grid]]){if(gid>=len)return;ulong iw=gid%p.w,t=gid/p.w,ih=t%p.h;t/=p.h;ulong c=t%p.ci,b=t/p.ci;ACC acc=ACC(0);ulong ohlo,ohhi,owlo,owhi;if(!window_range(ih,p.sh,p.ph,p.kh,p.oh,ohlo,ohhi)||!window_range(iw,p.sw,p.pw,p.kw,p.ow,owlo,owhi)){out[gid]=FROM_ACC(acc);return;}for(ulong oh=ohlo;oh<=ohhi;oh++)for(ulong ow=owlo;ow<=owhi;ow++){bool owns=op==1;ACC peak=ACC(0);ulong besth=0,bestw=0;bool first=true;for(ulong kh=0;kh<p.kh;kh++){ulong sh;if(!source_pos(oh,kh,p.sh,1,p.ph,p.h,sh))continue;for(ulong kw=0;kw<p.kw;kw++){ulong sw;if(!source_pos(ow,kw,p.sw,1,p.pw,p.w,sw))continue;ACC v=TO_ACC(x[xo+b*xs[0]+c*xs[1]+sh*xs[2]+sw*xs[3]]);if(first||(!value_nan(peak)&&(value_nan(v)||v>peak))){peak=v;besth=sh;bestw=sw;}first=false;}}if(op==0)owns=besth==ih&&bestw==iw;else owns=owns&&ih+p.ph>=oh*p.sh&&ih+p.ph<oh*p.sh+p.kh&&iw+p.pw>=ow*p.sw&&iw+p.pw<ow*p.sw+p.kw;if(owns){ACC v=TO_ACC(g[go+b*gs[0]+c*gs[1]+oh*gs[2]+ow*gs[3]]);acc+=op==1?v/ACC(p.kh*p.kw):v;}}out[gid]=FROM_ACC(acc);}
CONV_KERNELS(half,float,f16,IDENTITY_F32,FROM_F16)
CONV_KERNELS(float,float,f32,IDENTITY_F32,FROM_F32)
CONV_KERNELS(long,long,i64,IDENTITY_I64,FROM_I64)

#define FUSED_FLOAT(TYPE, NAME, FROM) \
kernel void softmax_##NAME(device const TYPE* x [[buffer(0)]],device TYPE* out [[buffer(1)]],constant ulong* d [[buffer(2)]],constant ulong* s [[buffer(3)]],constant uint& r [[buffer(4)]],constant ulong& off [[buffer(5)]],constant ulong& rows [[buffer(6)]],constant ulong& width [[buffer(7)]],uint row [[thread_position_in_grid]]){if(row>=rows)return;ulong base=reduced_offset(row,d,s,r,r-1,off);float peak=-INFINITY;bool nan=false;for(ulong c=0;c<width;c++){float v=float(x[base+c*s[r-1]]);nan|=isnan(v);peak=max(peak,v);}if(nan){for(ulong c=0;c<width;c++)out[row*width+c]=FROM(NAN);return;}if(peak==-INFINITY){for(ulong c=0;c<width;c++)out[row*width+c]=FROM(0);return;}float sum=0;for(ulong c=0;c<width;c++)sum+=exp(float(x[base+c*s[r-1]])-peak);for(ulong c=0;c<width;c++)out[row*width+c]=FROM(exp(float(x[base+c*s[r-1]])-peak)/sum);} \
kernel void layer_norm_##NAME(device const TYPE* x [[buffer(0)]],device const TYPE* w [[buffer(1)]],device const TYPE* b [[buffer(2)]],device TYPE* out [[buffer(3)]],device float* xhat [[buffer(4)]],device float* invout [[buffer(5)]],constant ulong* xd [[buffer(6)]],constant ulong* xs [[buffer(7)]],constant uint& xr [[buffer(8)]],constant ulong& xo [[buffer(9)]],constant ulong* ws [[buffer(10)]],constant ulong& woff [[buffer(11)]],constant ulong* bs [[buffer(12)]],constant ulong& boff [[buffer(13)]],constant ulong& rows [[buffer(14)]],constant ulong& width [[buffer(15)]],constant float& eps [[buffer(16)]],constant uint& save [[buffer(17)]],uint row [[thread_position_in_grid]]){if(row>=rows)return;ulong base=reduced_offset(row,xd,xs,xr,xr-1,xo);float mean=0;for(ulong c=0;c<width;c++)mean+=float(x[base+c*xs[xr-1]]);mean/=float(width);float var=0;for(ulong c=0;c<width;c++){float z=float(x[base+c*xs[xr-1]])-mean;var+=z*z;}float inv=rsqrt(var/float(width)+eps);if(save)invout[row]=inv;for(ulong c=0;c<width;c++){float z=(float(x[base+c*xs[xr-1]])-mean)*inv;if(save)xhat[row*width+c]=z;out[row*width+c]=FROM(z*float(w[woff+c*ws[0]])+float(b[boff+c*bs[0]]));}} \
kernel void layer_norm_backward_##NAME(device const TYPE* g [[buffer(0)]],device const float* xhat [[buffer(1)]],device const float* inv [[buffer(2)]],device const TYPE* w [[buffer(3)]],device TYPE* out [[buffer(4)]],constant ulong* gd [[buffer(5)]],constant ulong* gs [[buffer(6)]],constant uint& gr [[buffer(7)]],constant ulong& go [[buffer(8)]],constant ulong* hd [[buffer(9)]],constant ulong* hs [[buffer(10)]],constant uint& hr [[buffer(11)]],constant ulong& ho [[buffer(12)]],constant ulong* is [[buffer(13)]],constant ulong& io [[buffer(14)]],constant ulong* ws [[buffer(15)]],constant ulong& wo [[buffer(16)]],constant ulong& rows [[buffer(17)]],constant ulong& width [[buffer(18)]],uint row [[thread_position_in_grid]]){if(row>=rows)return;ulong gb=reduced_offset(row,gd,gs,gr,gr-1,go),hb=reduced_offset(row,hd,hs,hr,hr-1,ho);float sum=0,sumh=0;for(ulong c=0;c<width;c++){float dy=float(g[gb+c*gs[gr-1]])*float(w[wo+c*ws[0]]),h=xhat[hb+c*hs[hr-1]];sum+=dy;sumh+=dy*h;}float iv=inv[reduced_offset(row,gd,is,gr,gr-1,io)];for(ulong c=0;c<width;c++){float dy=float(g[gb+c*gs[gr-1]])*float(w[wo+c*ws[0]]),h=xhat[hb+c*hs[hr-1]];out[row*width+c]=FROM(iv*(dy-(sum+h*sumh)/float(width)));}}
FUSED_FLOAT(half,f16,FROM_F16)
FUSED_FLOAT(float,f32,FROM_F32)

#define PARALLEL_WIDTH 256
static float parallel_sum(float value, uint tid, threadgroup float* scratch) {
    float lane_sum = simd_sum(value);
    if ((tid & 31) == 0) scratch[tid >> 5] = lane_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < PARALLEL_WIDTH / 32; ++i) total += scratch[i];
        scratch[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}
static float parallel_max(float value, uint tid, threadgroup float* scratch) {
    float lane_max = simd_max(value);
    if ((tid & 31) == 0) scratch[tid >> 5] = lane_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float peak = -INFINITY;
        for (uint i = 0; i < PARALLEL_WIDTH / 32; ++i) peak = max(peak, scratch[i]);
        scratch[0] = peak;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}
static float parallel_min(float value, uint tid, threadgroup float* scratch) {
    float lane_min = simd_min(value);
    if ((tid & 31) == 0) scratch[tid >> 5] = lane_min;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float low = INFINITY;
        for (uint i = 0; i < PARALLEL_WIDTH / 32; ++i) low = min(low, scratch[i]);
        scratch[0] = low;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}
#define PARALLEL_FLOAT(TYPE, NAME, FROM) \
kernel void reduce_parallel_##NAME(device const TYPE* x [[buffer(0)]],device TYPE* out [[buffer(1)]],constant ulong* d [[buffer(2)]],constant ulong* s [[buffer(3)]],constant uint& r [[buffer(4)]],constant ulong& off [[buffer(5)]],constant ulong& out_len [[buffer(6)]],constant uint& axis [[buffer(7)]],constant uint& op [[buffer(8)]],uint row [[threadgroup_position_in_grid]],uint tid [[thread_position_in_threadgroup]]){threadgroup float vals[PARALLEL_WIDTH];threadgroup float flags[PARALLEL_WIDTH];if(row>=out_len)return;ulong n=d[axis],base=reduced_offset(row,d,s,r,axis,off);float acc=op<2?0.0f:(op==2?-INFINITY:INFINITY),nan=0.0f;for(ulong i=tid;i<n;i+=PARALLEL_WIDTH){float v=float(x[base+i*s[axis]]);nan+=float(isnan(v));if(op<2)acc+=v;else if(op==2)acc=max(acc,v);else acc=min(acc,v);}nan=parallel_sum(nan,tid,flags);acc=op<2?parallel_sum(acc,tid,vals):(op==2?parallel_max(acc,tid,vals):parallel_min(acc,tid,vals));if(tid==0){float v=nan>0.0f?NAN:acc;if(op==1)v/=float(n);out[row]=FROM(v);}} \
kernel void softmax_parallel_##NAME(device const TYPE* x [[buffer(0)]],device TYPE* out [[buffer(1)]],constant ulong* d [[buffer(2)]],constant ulong* s [[buffer(3)]],constant uint& r [[buffer(4)]],constant ulong& off [[buffer(5)]],constant ulong& rows [[buffer(6)]],constant ulong& width [[buffer(7)]],uint row [[threadgroup_position_in_grid]],uint tid [[thread_position_in_threadgroup]]){threadgroup float vals[PARALLEL_WIDTH];threadgroup float flags[PARALLEL_WIDTH];if(row>=rows)return;ulong base=reduced_offset(row,d,s,r,r-1,off);float peak=-INFINITY,nan=0.0f;for(ulong c=tid;c<width;c+=PARALLEL_WIDTH){float v=float(x[base+c*s[r-1]]);nan+=float(isnan(v));peak=max(peak,v);}peak=parallel_max(peak,tid,vals);nan=parallel_sum(nan,tid,flags);float sum=0.0f;if(nan==0.0f&&peak!=-INFINITY)for(ulong c=tid;c<width;c+=PARALLEL_WIDTH)sum+=exp(float(x[base+c*s[r-1]])-peak);sum=parallel_sum(sum,tid,vals);for(ulong c=tid;c<width;c+=PARALLEL_WIDTH)out[row*width+c]=nan>0.0f?FROM(NAN):(peak==-INFINITY?FROM(0):FROM(exp(float(x[base+c*s[r-1]])-peak)/sum));} \
kernel void layer_norm_parallel_##NAME(device const TYPE* x [[buffer(0)]],device const TYPE* w [[buffer(1)]],device const TYPE* b [[buffer(2)]],device TYPE* out [[buffer(3)]],device float* xhat [[buffer(4)]],device float* invout [[buffer(5)]],constant ulong* xd [[buffer(6)]],constant ulong* xs [[buffer(7)]],constant uint& xr [[buffer(8)]],constant ulong& xo [[buffer(9)]],constant ulong* ws [[buffer(10)]],constant ulong& woff [[buffer(11)]],constant ulong* bs [[buffer(12)]],constant ulong& boff [[buffer(13)]],constant ulong& rows [[buffer(14)]],constant ulong& width [[buffer(15)]],constant float& eps [[buffer(16)]],constant uint& save [[buffer(17)]],uint row [[threadgroup_position_in_grid]],uint tid [[thread_position_in_threadgroup]]){threadgroup float vals[PARALLEL_WIDTH];if(row>=rows)return;ulong base=reduced_offset(row,xd,xs,xr,xr-1,xo);float sum=0.0f;for(ulong c=tid;c<width;c+=PARALLEL_WIDTH)sum+=float(x[base+c*xs[xr-1]]);float mean=parallel_sum(sum,tid,vals)/float(width),var=0.0f;threadgroup_barrier(mem_flags::mem_threadgroup);/* all must read vals[0] before the next sum reuses it */for(ulong c=tid;c<width;c+=PARALLEL_WIDTH){float z=float(x[base+c*xs[xr-1]])-mean;var+=z*z;}float inv=rsqrt(parallel_sum(var,tid,vals)/float(width)+eps);if(save&&tid==0)invout[row]=inv;for(ulong c=tid;c<width;c+=PARALLEL_WIDTH){float z=(float(x[base+c*xs[xr-1]])-mean)*inv;if(save)xhat[row*width+c]=z;out[row*width+c]=FROM(z*float(w[woff+c*ws[0]])+float(b[boff+c*bs[0]]));}} \
kernel void layer_norm_backward_parallel_##NAME(device const TYPE* g [[buffer(0)]],device const float* xhat [[buffer(1)]],device const float* inv [[buffer(2)]],device const TYPE* w [[buffer(3)]],device TYPE* out [[buffer(4)]],constant ulong* gd [[buffer(5)]],constant ulong* gs [[buffer(6)]],constant uint& gr [[buffer(7)]],constant ulong& go [[buffer(8)]],constant ulong* hd [[buffer(9)]],constant ulong* hs [[buffer(10)]],constant uint& hr [[buffer(11)]],constant ulong& ho [[buffer(12)]],constant ulong* is [[buffer(13)]],constant ulong& io [[buffer(14)]],constant ulong* ws [[buffer(15)]],constant ulong& wo [[buffer(16)]],constant ulong& rows [[buffer(17)]],constant ulong& width [[buffer(18)]],uint row [[threadgroup_position_in_grid]],uint tid [[thread_position_in_threadgroup]]){threadgroup float sums[PARALLEL_WIDTH];threadgroup float sumhs[PARALLEL_WIDTH];if(row>=rows)return;ulong gb=reduced_offset(row,gd,gs,gr,gr-1,go),hb=reduced_offset(row,hd,hs,hr,hr-1,ho);float sum=0.0f,sumh=0.0f;for(ulong c=tid;c<width;c+=PARALLEL_WIDTH){float dy=float(g[gb+c*gs[gr-1]])*float(w[wo+c*ws[0]]),h=xhat[hb+c*hs[hr-1]];sum+=dy;sumh+=dy*h;}sum=parallel_sum(sum,tid,sums);sumh=parallel_sum(sumh,tid,sumhs);float iv=inv[reduced_offset(row,gd,is,gr,gr-1,io)];for(ulong c=tid;c<width;c+=PARALLEL_WIDTH){float dy=float(g[gb+c*gs[gr-1]])*float(w[wo+c*ws[0]]),h=xhat[hb+c*hs[hr-1]];out[row*width+c]=FROM(iv*(dy-(sum+h*sumh)/float(width)));}}
PARALLEL_FLOAT(half,f16,FROM_F16)
PARALLEL_FLOAT(float,f32,FROM_F32)

#define OPT_KERNELS(TYPE, NAME, FROM) \
kernel void sgd_##NAME(device const TYPE* p [[buffer(0)]],device const TYPE* g [[buffer(1)]],device const float* vin [[buffer(2)]],device TYPE* pout [[buffer(3)]],device float* vout [[buffer(4)]],constant ulong& len [[buffer(5)]],constant float* hp [[buffer(6)]],constant uint& hasv [[buffer(7)]],constant uint& usem [[buffer(8)]],uint gid [[thread_position_in_grid]]){if(gid>=len)return;float pv=float(p[gid]),grad=float(g[gid])+hp[2]*pv,dir=hasv?hp[1]*vin[gid]+grad:grad;if(usem)vout[gid]=dir;pout[gid]=FROM(pv-hp[0]*dir);} \
kernel void adam_##NAME(device const TYPE* p [[buffer(0)]],device const TYPE* g [[buffer(1)]],device const float* mi [[buffer(2)]],device const float* vi [[buffer(3)]],device TYPE* po [[buffer(4)]],device float* mo [[buffer(5)]],device float* vo [[buffer(6)]],constant ulong& len [[buffer(7)]],constant float* h [[buffer(8)]],uint gid [[thread_position_in_grid]]){if(gid>=len)return;float pv=float(p[gid]),grad=float(g[gid]);bool dec=h[7]==1.0f;if(!dec)grad+=h[4]*pv;float m=h[1]*mi[gid]+(1-h[1])*grad,v=h[2]*vi[gid]+(1-h[2])*grad*grad,next=dec?pv*(1-h[0]*h[4]):pv;next-=h[0]*(m/h[5])/(sqrt(v/h[6])+h[3]);po[gid]=FROM(next);mo[gid]=m;vo[gid]=v;}
OPT_KERNELS(half,f16,FROM_F16)
OPT_KERNELS(float,f32,FROM_F32)
