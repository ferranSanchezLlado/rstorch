#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// CUDA counterpart of the scalar Metal kernels. All scalar launch parameters
// are passed by value; shape and stride arrays remain device pointers.
using u64 = uint64_t;
using i64 = int64_t;
using u32 = uint32_t;
using u8 = uint8_t;

static __device__ __forceinline__ u64 global_id() {
    return (u64)blockIdx.x * blockDim.x + threadIdx.x;
}

static __device__ __forceinline__ u64 view_offset(
    u64 logical, const u64* dims, const u64* strides, u32 rank, u64 offset
) {
    for (u32 axis = rank; axis > 0; --axis) {
        u64 dim = dims[axis - 1];
        if (dim != 0) {
            offset += (logical % dim) * strides[axis - 1];
            logical /= dim;
        }
    }
    return offset;
}

static __device__ __forceinline__ u64 logical_coord(
    u64 logical, const u64* dims, u32 rank, u32 wanted
) {
    for (u32 axis = rank; axis > 0; --axis) {
        u64 dim = dims[axis - 1];
        u64 coord = dim == 0 ? 0 : logical % dim;
        if (axis - 1 == wanted) return coord;
        if (dim != 0) logical /= dim;
    }
    return 0;
}

static __device__ __forceinline__ u64 reduced_offset(
    u64 outer, const u64* dims, const u64* strides,
    u32 rank, u32 reduced_axis, u64 offset
) {
    for (u32 axis = rank; axis > 0; --axis) {
        u32 a = axis - 1;
        if (a == reduced_axis) continue;
        u64 dim = dims[a];
        if (dim != 0) {
            offset += (outer % dim) * strides[a];
            outer /= dim;
        }
    }
    return offset;
}

static __device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
static __device__ __forceinline__ float to_f32(float v) { return v; }
static __device__ __forceinline__ i64 to_i64(i64 v) { return v; }
static __device__ __forceinline__ __half from_f16(float v) { return __float2half_rn(v); }
static __device__ __forceinline__ float from_f32(float v) { return v; }
static __device__ __forceinline__ i64 from_i64(i64 v) { return v; }
static __device__ __forceinline__ bool value_nan(float v) { return isnan(v); }
static __device__ __forceinline__ bool value_nan(i64) { return false; }

static __device__ __forceinline__ i64 wrap_add(i64 a, i64 b) {
    return (i64)((u64)a + (u64)b);
}
static __device__ __forceinline__ i64 wrap_sub(i64 a, i64 b) {
    return (i64)((u64)a - (u64)b);
}
static __device__ __forceinline__ i64 wrap_mul(i64 a, i64 b) {
    return (i64)((u64)a * (u64)b);
}
static __device__ __forceinline__ i64 safe_div(i64 a, i64 b) {
    const i64 low = (i64)(UINT64_C(1) << 63);
    return b == 0 ? 0 : (a == low && b == -1 ? low : a / b);
}

// The shape that all operands of an elementwise kernel have, outermost axis first,
// and where each of them lies. The host has merged the axes that are contiguous in
// every operand, so dense ones have a single axis and need no division. As launch
// parameters they are constants to the kernel, while arrays on the device would be
// read again for every element.
#define MAX_AXES 6
struct Axes { u32 rank; u32 dims[MAX_AXES]; };
struct Operand { u64 offset; u64 strides[MAX_AXES]; };
struct Place {
    u64 at[MAX_AXES];
    __device__ __forceinline__ Place(u64 logical, const Axes& axes) {
        at[0] = logical;
        if (axes.rank == 1) return;
        u32 rest = (u32)logical;
#pragma unroll
        for (u32 axis = MAX_AXES - 1; axis > 0; --axis)
            if (axis < axes.rank) {
                const u32 quotient = rest / axes.dims[axis];
                at[axis] = rest - quotient * axes.dims[axis];
                rest = quotient;
            }
        at[0] = rest;
    }
    __device__ __forceinline__ u64 in(const Operand& operand, const Axes& axes) const {
        if (axes.rank == 1 && operand.strides[0] == 1) return operand.offset + at[0];
        u64 offset = operand.offset + at[0] * operand.strides[0];
#pragma unroll
        for (u32 axis = 1; axis < MAX_AXES; ++axis)
            if (axis < axes.rank) offset += at[axis] * operand.strides[axis];
        return offset;
    }
};

#define COPY_KERNEL(TYPE, NAME) \
extern "C" __global__ void copy_##NAME(const TYPE* src, TYPE* dst, u64 len, Axes axes, Operand from, Operand to) { \
    u64 gid=global_id(); if(gid<len){Place at(gid,axes);dst[at.in(to,axes)]=src[at.in(from,axes)];} \
}
COPY_KERNEL(__half, f16)
COPY_KERNEL(float, f32)
COPY_KERNEL(i64, i64)
COPY_KERNEL(u8, bool)

extern "C" __global__ void full_f16(__half* out, u64 len, float value) {
    u64 gid = global_id();
    if (gid < len) out[gid] = from_f16(value);
}
extern "C" __global__ void full_f32(float* out, u64 len, float value) {
    u64 gid = global_id();
    if (gid < len) out[gid] = value;
}
extern "C" __global__ void full_i64(i64* out, u64 len, i64 value) {
    u64 gid = global_id();
    if (gid < len) out[gid] = value;
}
extern "C" __global__ void full_bool(u8* out, u64 len, u32 value) {
    u64 gid = global_id();
    if (gid < len) out[gid] = (u8)value;
}

// One thread per index; the smallest failing position wins, so the report names
// the first bad index in logical order whichever thread finds one first. The host
// has filled `first_bad` with the largest value.
extern "C" __global__ void validate_indices(
    const i64* idx, unsigned long long* first_bad, const u64* dims, const u64* strides,
    u32 rank, u64 offset, u64 len, u64 bound, u64 slot
) {
    u64 gid = global_id();
    if (gid >= len) return;
    i64 v = idx[view_offset(gid, dims, strides, rank, offset)];
    if (v < 0 || (u64)v >= bound) atomicMin(first_bad + slot, (unsigned long long)gid);
}

// `powf` has the special cases of the CPU's. Integer `pow` is declined by the host;
// that overload only lets the macro instantiate.
static __device__ __forceinline__ float raise(float base, float exponent) { return powf(base, exponent); }
static __device__ __forceinline__ i64 raise(i64 base, i64) { return base; }

#define FLOAT_ADD(a,b) ((a)+(b))
#define FLOAT_SUB(a,b) ((a)-(b))
#define FLOAT_MUL(a,b) ((a)*(b))
#define FLOAT_DIV(a,b) ((a)/(b))
#define INT_ADD(a,b) wrap_add((a),(b))
#define INT_SUB(a,b) wrap_sub((a),(b))
#define INT_MUL(a,b) wrap_mul((a),(b))
#define INT_DIV(a,b) safe_div((a),(b))

// What runs in order along a long axis takes several launches, so that a driver with
// a time limit does not kill them: `resume` goes on from what `out` holds, and
// `arg_reduce` looks at positions `start` to `end`, from the best one before them.
#define NUMERIC_KERNELS(TYPE, ACC, NAME, TO, FROM, ADD, SUB, MUL, DIV) \
extern "C" __global__ void binary_##NAME(const TYPE* lhs,const TYPE* rhs,TYPE* out,u64 len,u32 op,Axes axes,Operand lv,Operand rv){ \
 u64 gid=global_id();if(gid>=len)return;Place at(gid,axes);ACC a=TO(lhs[at.in(lv,axes)]),b=TO(rhs[at.in(rv,axes)]),v; \
 switch(op){case 0:v=ADD(a,b);break;case 1:v=SUB(a,b);break;case 2:v=MUL(a,b);break;case 3:v=DIV(a,b);break;case 4:v=value_nan(a)?a:(value_nan(b)?b:(a>=b?a:b));break;case 5:v=value_nan(a)?a:(value_nan(b)?b:(a<=b?a:b));break;default:v=raise(a,b);}out[gid]=FROM(v); \
} \
extern "C" __global__ void scalar_##NAME(const TYPE* x,TYPE* out,u64 len,ACC scalar,u32 op,Axes axes,Operand xv){ \
 u64 gid=global_id();if(gid>=len)return;Place at(gid,axes);ACC a=TO(x[at.in(xv,axes)]),b=scalar,v;switch(op){case 0:v=ADD(a,b);break;case 1:v=SUB(a,b);break;case 2:v=MUL(a,b);break;case 3:v=DIV(a,b);break;case 4:v=value_nan(a)?a:(value_nan(b)?b:(a>=b?a:b));break;case 5:v=value_nan(a)?a:(value_nan(b)?b:(a<=b?a:b));break;default:v=raise(a,b);}out[gid]=FROM(v); \
} \
extern "C" __global__ void compare_##NAME(const TYPE* lhs,const TYPE* rhs,u8* out,u64 len,u32 op,Axes axes,Operand lv,Operand rv){ \
 u64 gid=global_id();if(gid>=len)return;Place at(gid,axes);ACC a=TO(lhs[at.in(lv,axes)]),b=TO(rhs[at.in(rv,axes)]);bool v;switch(op){case 0:v=a==b;break;case 1:v=a!=b;break;case 2:v=a<b;break;case 3:v=a<=b;break;case 4:v=a>b;break;default:v=a>=b;}out[gid]=(u8)v; \
} \
extern "C" __global__ void reduce_##NAME(const TYPE* x,TYPE* out,const u64* d,const u64* s,u32 r,u64 off,u64 out_len,u32 axis,u32 op,u32 resume){ \
 u64 gid=global_id();if(gid>=out_len)return;u64 base=reduced_offset(gid,d,s,r,axis,off),n=d[axis];ACC acc=resume?TO(out[gid]):(ACC)(op==4);for(u64 i=0;i<n;i++){ACC v=TO(x[base+i*s[axis]]);if(op<2)acc=ADD(acc,v);else if(op==4)acc=MUL(acc,v);else if(i==0&&!resume)acc=v;else if(value_nan(acc)||value_nan(v))acc=ADD(acc,v);else if(op==2)acc=acc>=v?acc:v;else acc=acc<=v?acc:v;}if(op==1)acc=DIV(acc,(ACC)n);out[gid]=FROM(acc); \
} \
extern "C" __global__ void arg_reduce_##NAME(const TYPE* x,i64* out,const u64* d,const u64* s,u32 r,u64 off,u64 out_len,u32 axis,u32 op,u64 start,u64 end){ \
 u64 gid=global_id();if(gid>=out_len)return;u64 base=reduced_offset(gid,d,s,r,axis,off),best=start?(u64)out[gid]:0;ACC bv=TO(x[base+best*s[axis]]);for(u64 i=start;i<end;i++){ACC v=TO(x[base+i*s[axis]]);bool better=value_nan(bv)?false:(value_nan(v)?true:(op==0?v>bv:v<bv));if(better){bv=v;best=i;}}out[gid]=(i64)best; \
} \
extern "C" __global__ void matmul_##NAME(const TYPE* lhs,const TYPE* rhs,TYPE* out,const u64* bd,const u64* lbs,const u64* rbs,u32 br,const u64* p,u64 len,u32 resume){ \
 u64 gid=global_id();if(gid>=len)return;u64 m=p[0],k=p[1],n=p[2],li=p[3],ri=p[4],batch=gid/(m*n),within=gid%(m*n),b=batch;for(u32 a=br;a>0;--a){u64 dim=bd[a-1],c=dim==0?0:b%dim;if(dim)b/=dim;li+=c*lbs[a-1];ri+=c*rbs[a-1];}u64 row=within/n,col=within%n;ACC acc=resume?TO(out[gid]):(ACC)0;for(u64 q=0;q<k;q++)acc=ADD(acc,MUL(TO(lhs[li+row*p[5]+q*p[6]]),TO(rhs[ri+q*p[7]+col*p[8]])));out[gid]=FROM(acc); \
}
NUMERIC_KERNELS(__half,float,f16,to_f32,from_f16,FLOAT_ADD,FLOAT_SUB,FLOAT_MUL,FLOAT_DIV)
NUMERIC_KERNELS(float,float,f32,to_f32,from_f32,FLOAT_ADD,FLOAT_SUB,FLOAT_MUL,FLOAT_DIV)
NUMERIC_KERNELS(i64,i64,i64,to_i64,from_i64,INT_ADD,INT_SUB,INT_MUL,INT_DIV)

// The matrix product under matmul and convolution: `out = lhs @ rhs`, `m` by `k` by
// `n`, one after another for every layer of the grid.
//
// Every thread computes GEMM_EDGE by GEMM_EDGE neighbouring outputs, whose sums stay
// in its registers. A block of threads shares GEMM_DEPTH columns of `lhs` and rows
// of `rhs` at a time, which they pack into shared memory. That is where strides, F16
// and the ragged edges (packed as zeros) are dealt with, and it makes for one read of
// shared memory for every four multiply-adds, which is what a GPU of this kind can do
// at once. A block is 8 by 8 or 8 by 16 threads: the more it computes the more it
// shares, but its registers have to leave room for two others on the same GPU core.
// Four threads down do for up to 32 rows.
//
// Terms are added in order of their depth, each with one rounding, starting from what
// `out` holds if `resume` is set. So a result does not depend on the size of a block,
// nor on how often a deep product was cut at a multiple of GEMM_DEPTH.
#define GEMM_DEPTH 16
#define GEMM_EDGE 8
#define GEMM_SPAN 128
static __device__ __forceinline__ void narrow(__half* to, float v) { *to = from_f16(v); }
static __device__ __forceinline__ void narrow(float* to, float v) { *to = v; }

// What a thread is to pack of one operand. A tile is `size` rows of `lhs`, or columns
// of `rhs`, by GEMM_DEPTH; the thread takes element `line`, `depth` and those that
// follow by `line_step` and `depth_step`, `count` in all, which is a multiple of 8.
// One of the steps is zero. With `along` the threads of a warp are neighbours in
// depth, and otherwise on neighbouring lines, whichever lie next to each other in
// memory. In a block with fewer threads than lines, each then has several `parts`.
struct Share {
    u32 line, depth, line_step, depth_step, count;
    __device__ __forceinline__ Share(bool along, u32 size, u32 part) {
        const u32 threads = blockDim.x * blockDim.y, thread = threadIdx.y * blockDim.x + threadIdx.x;
        const u32 shift = 31 - __clz(size);
        line = along ? thread / GEMM_DEPTH : (thread & (size - 1)) + part * threads;
        depth = along ? thread % GEMM_DEPTH : thread >> shift;
        line_step = along ? threads / GEMM_DEPTH : 0;
        depth_step = along ? 0 : max(threads >> shift, 1u);
        count = along ? size * GEMM_DEPTH / threads : GEMM_DEPTH / depth_step;
    }
    static __device__ __forceinline__ u32 parts(bool along, u32 size) {
        const u32 threads = blockDim.x * blockDim.y;
        return along || threads >= size ? 1 : size / threads;
    }
};

// Packs `share` of a tile of an operand that is dense or strided: `from[at]` is the
// first element, the others follow by `step`, and only `inside` of them exist. The
// rest are zeros, for which reading the first element of the operand saves a branch.
// All reads are under way before the first is waited for.
template <typename TYPE>
static __device__ __forceinline__ void pack(float* tile, const Share& share, const TYPE* from, u32 at, u32 step, u32 inside) {
    u32 slot = share.depth * GEMM_SPAN + share.line;
    const u32 slot_step = share.depth_step * GEMM_SPAN + share.line_step;
    for (u32 done = 0; done < share.count; done += 8) {
        float value[8];
#pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            const float v = to_f32(from[done + i < inside ? at : 0]);
            value[i] = done + i < inside ? v : 0.0f;
            at += step;
        }
#pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            tile[slot] = value[i];
            slot += slot_step;
        }
    }
}

// How many elements of `share` come before the ends of the operand, `lines` and
// `depths` away from the tile.
static __device__ __forceinline__ u32 inside(const Share& share, u32 lines, u32 depths) {
    if (share.line >= lines || share.depth >= depths) return 0;
    return share.line_step ? (lines - share.line + share.line_step - 1) / share.line_step
                           : (depths - share.depth + share.depth_step - 1) / share.depth_step;
}

template <typename Factors, typename OUT>
static __device__ __forceinline__ void gemm(Factors& factors, OUT* out, u32 m, u32 k, u32 n, u32 col, u64 layer, bool resume) {
    __shared__ float4 left[GEMM_DEPTH][GEMM_SPAN / 4], right[GEMM_DEPTH][GEMM_SPAN / 4];
    const u32 row = blockIdx.y * blockDim.y * GEMM_EDGE;
    const u32 top = row + threadIdx.y * GEMM_EDGE, first = col + threadIdx.x * GEMM_EDGE;
    const u32 up = threadIdx.y * (GEMM_EDGE / 4), across = threadIdx.x * (GEMM_EDGE / 4);
    OUT* const at = out + (layer * m + top) * n + first;
    float sum[GEMM_EDGE][GEMM_EDGE];
#pragma unroll
    for (u32 i = 0; i < GEMM_EDGE; ++i)
#pragma unroll
        for (u32 j = 0; j < GEMM_EDGE; ++j)
            sum[i][j] = resume && top + i < m && first + j < n ? to_f32(at[(u64)i * n + j]) : 0.0f;
    for (u32 q = 0; q < k; q += GEMM_DEPTH) {
        factors.pack_tiles((float*)left, (float*)right, row, m, q, k, col, n);
        __syncthreads();
#pragma unroll 4
        for (u32 d = 0; d < GEMM_DEPTH; ++d) {
            const float4 a0 = left[d][up], a1 = left[d][up + 1], b0 = right[d][across], b1 = right[d][across + 1];
            const float a[GEMM_EDGE] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[GEMM_EDGE] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (u32 i = 0; i < GEMM_EDGE; ++i)
#pragma unroll
                for (u32 j = 0; j < GEMM_EDGE; ++j) sum[i][j] = fmaf(a[i], b[j], sum[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (u32 i = 0; i < GEMM_EDGE; ++i)
#pragma unroll
        for (u32 j = 0; j < GEMM_EDGE; ++j)
            if (top + i < m && first + j < n) narrow(at + (u64)i * n + j, sum[i][j]);
}

// The factors of a matmul, as they lie in memory.
template <typename TYPE>
struct Matrices {
    const TYPE *lhs, *rhs;
    u32 lhs_row, lhs_depth, rhs_depth, rhs_col;
    __device__ __forceinline__ Matrices(const TYPE* a, const TYPE* b, const u64* p)
        : lhs(a), rhs(b), lhs_row(p[5]), lhs_depth(p[6]), rhs_depth(p[7]), rhs_col(p[8]) {}
    __device__ __forceinline__ void pack_tiles(float* left, float* right, u32 row, u32 m, u32 q, u32 k, u32 col, u32 n) const {
        const u32 height = blockDim.y * GEMM_EDGE, width = blockDim.x * GEMM_EDGE;
        for (u32 part = 0; part < Share::parts(lhs_depth == 1, height); ++part) {
            const Share share(lhs_depth == 1, height, part);
            pack(left, share, lhs, (row + share.line) * lhs_row + (q + share.depth) * lhs_depth,
                 share.line_step * lhs_row + share.depth_step * lhs_depth, inside(share, m - min(m, row), k - q));
        }
        for (u32 part = 0; part < Share::parts(rhs_col != 1, width); ++part) {
            const Share share(rhs_col != 1, width, part);
            pack(right, share, rhs, (col + share.line) * rhs_col + (q + share.depth) * rhs_depth,
                 share.line_step * rhs_col + share.depth_step * rhs_depth, inside(share, n - min(n, col), k - q));
        }
    }
};
#define GEMM_KERNEL(TYPE, NAME) \
extern "C" __global__ void gemm_##NAME(const TYPE* lhs,const TYPE* rhs,TYPE* out,const u64* bd,const u64* lbs,const u64* rbs,u32 br,const u64* p,u32 resume){ \
 u64 li=p[3],ri=p[4],b=blockIdx.z;for(u32 a=br;a>0;--a){u64 dim=bd[a-1],c=b%dim;b/=dim;li+=c*lbs[a-1];ri+=c*rbs[a-1];} \
 Matrices<TYPE> factors(lhs+li,rhs+ri,p); \
 gemm(factors,out,(u32)p[0],(u32)p[1],(u32)p[2],blockIdx.x*blockDim.x*GEMM_EDGE,blockIdx.z,resume!=0); \
}
GEMM_KERNEL(__half,f16)
GEMM_KERNEL(float,f32)

extern "C" __global__ void compare_bool(const u8* lhs,const u8* rhs,u8* out,u64 len,u32 op,Axes axes,Operand lv,Operand rv){
 u64 gid=global_id();if(gid>=len)return;Place at(gid,axes);u8 a=lhs[at.in(lv,axes)],b=rhs[at.in(rv,axes)];bool v;switch(op){case 0:v=a==b;break;case 1:v=a!=b;break;case 2:v=a<b;break;case 3:v=a<=b;break;case 4:v=a>b;break;default:v=a>=b;}out[gid]=(u8)v;
}

static __device__ __forceinline__ float erf_accurate(float x) {
    float ax=fabsf(x),value;
    if(ax<0.84375f){float z=ax*ax;float r=0.1283791671f+z*(-0.3250421073f+z*(-0.0284817498f+z*(-0.0057702702f+z*-0.0000237630f)));float s=1.0f+z*(0.3979172111f+z*(0.0650222525f+z*(0.0050813062f+z*(0.0001324947f+z*-0.0000039602f))));value=ax+ax*(r/s);}
    else if(ax<1.25f){float z=ax-1.0f;float p=-0.0023621186f+z*(0.4148561060f+z*(-0.3722078800f+z*(0.3183466196f+z*(-0.1108946949f+z*(0.0354783051f+z*-0.0021663755f)))));float q=1.0f+z*(0.1064208820f+z*(0.5403979421f+z*(0.0718286559f+z*(0.1261712164f+z*(0.0136370836f+z*0.0119845001f)))));value=0.8450629115f+p/q;}
    else{float t=1.0f/(1.0f+0.5f*ax);float tau=t*expf(-ax*ax-1.26551223f+t*(1.00002368f+t*(0.37409196f+t*(0.09678418f+t*(-0.18628806f+t*(0.27886807f+t*(-1.13520398f+t*(1.48851587f+t*(-0.82215223f+t*0.17087277f)))))))));value=1.0f-tau;}
    return copysignf(value,x);
}

#define FLOAT_UNARY(TYPE,NAME,TO,FROM) \
extern "C" __global__ void unary_##NAME(const TYPE* x,TYPE* out,u64 len,u32 op,Axes axes,Operand xv){u64 gid=global_id();if(gid>=len)return;Place at(gid,axes);float v=TO(x[at.in(xv,axes)]),z;switch(op){case 0:z=isnan(v)?v:fmaxf(v,0.0f);break;case 1:z=0.5f*v*(1.0f+erf_accurate(v*0.7071067811865475f));break;case 2:z=expf(v);break;case 3:z=logf(v);break;case 4:z=sqrtf(v);break;case 5:{float a=fabsf(v);z=copysignf(a>=10.0f?1.0f:tanhf(a),v);}break;case 6:z=1.0f/(1.0f+expf(-v));break;case 7:z=-v;break;case 8:z=fabsf(v);break; \
 case 9:z=isnan(v)?v:(float)(v>0.0f)-(float)(v<0.0f);break;case 10:z=1.0f/v;break;case 11:z=floorf(v);break;case 12:z=ceilf(v);break;case 13:z=rintf(v);break;case 14:z=isnan(v)?v:erf_accurate(v);break; \
 case 15:z=expm1f(v);break;case 16:z=log1pf(v);break;case 17:z=sinf(v);break;default:z=cosf(v);}out[gid]=FROM(z);}
FLOAT_UNARY(__half,f16,to_f32,from_f16)
FLOAT_UNARY(float,f32,to_f32,from_f32)

extern "C" __global__ void unary_i64(const i64* x,i64* out,u64 len,u32 op,Axes axes,Operand xv){
 u64 gid=global_id();if(gid>=len)return;Place at(gid,axes);i64 v=x[at.in(xv,axes)],neg=(i64)(u64(0)-(u64)v);out[gid]=op==7?neg:(v<0?neg:v);
}

#define SELECT_KERNELS(TYPE,NAME,FROM,FILL) \
extern "C" __global__ void where_##NAME(const u8* c,const TYPE* t,const TYPE* f,TYPE* out,u64 len,Axes axes,Operand cv,Operand tv,Operand fv){u64 gid=global_id();if(gid>=len)return;Place at(gid,axes);out[gid]=c[at.in(cv,axes)]?t[at.in(tv,axes)]:f[at.in(fv,axes)];} \
extern "C" __global__ void masked_##NAME(const TYPE* x,const u8* m,TYPE* out,u64 len,FILL fill,Axes axes,Operand xv,Operand mv){u64 gid=global_id();if(gid>=len)return;Place at(gid,axes);out[gid]=m[at.in(mv,axes)]?FROM(fill):x[at.in(xv,axes)];}
SELECT_KERNELS(__half,f16,from_f16,float)
SELECT_KERNELS(float,f32,from_f32,float)
SELECT_KERNELS(i64,i64,from_i64,i64)
static __device__ __forceinline__ u8 from_bool_fill(float v){return (u8)v;}
SELECT_KERNELS(u8,bool,from_bool_fill,float)

static __device__ __forceinline__ i64 float_to_i64(float v){
 if(isnan(v))return 0;if(v>=0x1p63f)return INT64_MAX;if(v<=-0x1p63f)return INT64_MIN;return (i64)v;
}
#define CAST_KERNEL(FROM,TO,FN,TN,EXPR) \
extern "C" __global__ void cast_##FN##_to_##TN(const FROM* x,TO* out,u64 len,Axes axes,Operand xv){u64 gid=global_id();if(gid<len){Place at(gid,axes);FROM v=x[at.in(xv,axes)];out[gid]=(EXPR);}}
CAST_KERNEL(__half,float,f16,f32,to_f32(v))
CAST_KERNEL(float,__half,f32,f16,from_f16(v))
CAST_KERNEL(__half,i64,f16,i64,float_to_i64(to_f32(v)))
CAST_KERNEL(i64,__half,i64,f16,from_f16((float)v))
CAST_KERNEL(float,i64,f32,i64,float_to_i64(v))
CAST_KERNEL(i64,float,i64,f32,(float)v)
CAST_KERNEL(__half,u8,f16,bool,(u8)(to_f32(v)!=0.0f))
CAST_KERNEL(u8,__half,bool,f16,from_f16(v!=0?1.0f:0.0f))
CAST_KERNEL(float,u8,f32,bool,(u8)(v!=0.0f))
CAST_KERNEL(u8,float,bool,f32,(float)(v!=0))
CAST_KERNEL(i64,u8,i64,bool,(u8)(v!=0))
CAST_KERNEL(u8,i64,bool,i64,(i64)(v!=0))

#define INDEX_KERNELS(TYPE,NAME) \
extern "C" __global__ void index_select_##NAME(const TYPE* x,const i64* idx,TYPE* out,const u64* xd,const u64* xs,u32 xr,u64 xo,const u64* id,const u64* is,u32 ir,u64 io,const u64* od,u32 axis,u64 len){u64 gid=global_id();if(gid>=len)return;i64 raw=idx[view_offset(logical_coord(gid,od,xr,axis),id,is,ir,io)];if(raw<0||(u64)raw>=xd[axis]){out[gid]=TYPE();return;}u64 base=xo;for(u32 a=0;a<xr;a++){u64 c=logical_coord(gid,od,xr,a);base+=(a==axis?(u64)raw:c)*xs[a];}out[gid]=x[base];} \
extern "C" __global__ void gather_##NAME(const TYPE* x,const i64* idx,TYPE* out,const u64* xd,const u64* xs,u32 xr,u64 xo,const u64* id,const u64* is,u32 ir,u64 io,u32 axis,u64 len){u64 gid=global_id();if(gid>=len)return;i64 raw=idx[view_offset(gid,id,is,ir,io)];if(raw<0||(u64)raw>=xd[axis]){out[gid]=TYPE();return;}u64 base=xo;for(u32 a=0;a<xr;a++){u64 c=logical_coord(gid,id,ir,a);base+=(a==axis?(u64)raw:c)*xs[a];}out[gid]=x[base];}
INDEX_KERNELS(__half,f16)
INDEX_KERNELS(float,f32)
INDEX_KERNELS(i64,i64)
INDEX_KERNELS(u8,bool)

#define CONTIG_INDEX_KERNELS(TYPE,NAME) \
extern "C" __global__ void index_select_axis0_##NAME(const TYPE* x,const i64* idx,TYPE* out,u64 len,u64 inner,u64 bound){u64 gid=global_id();if(gid<len){u64 q=gid/inner,c=gid%inner;i64 raw=idx[q];out[gid]=(raw<0||(u64)raw>=bound)?TYPE():x[(u64)raw*inner+c];}} \
extern "C" __global__ void gather_last_##NAME(const TYPE* x,const i64* idx,TYPE* out,u64 len,u64 classes,u64 picks,u64 bound){u64 gid=global_id();if(gid<len){u64 row=gid/picks;i64 raw=idx[gid];out[gid]=(raw<0||(u64)raw>=bound)?TYPE():x[row*classes+(u64)raw];}}
CONTIG_INDEX_KERNELS(__half,f16)
CONTIG_INDEX_KERNELS(float,f32)
CONTIG_INDEX_KERNELS(i64,i64)
CONTIG_INDEX_KERNELS(u8,bool)

static __device__ __forceinline__ void atomic_accumulate(float* dst, float value) {
    atomicAdd(dst, value);
}
static __device__ __forceinline__ void atomic_accumulate(i64* dst, i64 value) {
    atomicAdd((unsigned long long*)dst, (unsigned long long)value);
}

// One thread per source element adds it to a dense `out`, which starts as a copy of
// the base, so the cost does not grow with the product of the two. `xd` are the
// dimensions of `out`. F16 is accumulated in F32 by the host.
#define ATOMIC_INDEX_KERNELS(TYPE,NAME) \
extern "C" __global__ void index_add_##NAME(const i64* idx,const TYPE* src,TYPE* out,const u64* xd,const u64* id,const u64* is,u32 ir,u64 io,const u64* sd,const u64* ss,u32 sr,u64 so,u32 axis,u64 len){u64 gid=global_id();if(gid>=len)return;u64 rest=gid,from=so,to=0,step=1;for(u32 a=sr;a-->0;){u64 c=rest%sd[a];rest/=sd[a];from+=c*ss[a];if(a==axis){i64 raw=idx[view_offset(c,id,is,ir,io)];if(raw<0||(u64)raw>=xd[a])return;c=(u64)raw;}to+=c*step;step*=xd[a];}atomic_accumulate(out+to,src[from]);} \
extern "C" __global__ void scatter_add_##NAME(const i64* idx,const TYPE* src,TYPE* out,const u64* xd,const u64* id,const u64* is,u32 ir,u64 io,const u64* ss,u64 so,u32 axis,u64 len){u64 gid=global_id();if(gid>=len)return;u64 rest=gid,from=so,to=0,step=1;for(u32 a=ir;a-->0;){u64 c=rest%id[a];rest/=id[a];from+=c*ss[a];if(a==axis){i64 raw=idx[view_offset(gid,id,is,ir,io)];if(raw<0||(u64)raw>=xd[a])return;c=(u64)raw;}to+=c*step;step*=xd[a];}atomic_accumulate(out+to,src[from]);} \
extern "C" __global__ void index_add_axis0_##NAME(const i64* idx,const TYPE* src,TYPE* out,u64 len,u64 inner,u64 bound,const u64* sd,const u64* ss,u32 sr,u64 so){u64 gid=global_id();if(gid<len){u64 q=gid/inner,c=gid%inner;i64 raw=idx[q];if(raw>=0&&(u64)raw<bound)atomic_accumulate(out+(u64)raw*inner+c,src[view_offset(gid,sd,ss,sr,so)]);}} \
extern "C" __global__ void scatter_add_last_##NAME(const i64* idx,const TYPE* src,TYPE* out,u64 len,u64 classes,u64 picks,const u64* sd,const u64* ss,u32 sr,u64 so){u64 gid=global_id();if(gid<len){u64 row=gid/picks;i64 raw=idx[gid];if(raw>=0&&(u64)raw<classes)atomic_accumulate(out+row*classes+(u64)raw,src[view_offset(gid,sd,ss,sr,so)]);}}
ATOMIC_INDEX_KERNELS(float,f32)
ATOMIC_INDEX_KERNELS(i64,i64)

// One pass of a bottom-up merge sort over positions along `axis`: sorted runs
// of `width` become sorted runs of twice that. Every element finds its own rank
// in the sibling run by binary search, so a pass is one thread per element with
// no barriers and any axis length. Ties keep the left run first, which is what
// makes the sort stable. NaN orders above every number. A launch computes `count`
// elements from `begin` on.
struct SortParams { u64 offset, stride; u32 axis_len, out_stride, rank, axis, width, descending; };
// An integer that orders like the float.
static __device__ __forceinline__ int sort_key(float v) {
    const int bits = __float_as_int(v), size = bits & 0x7fffffff;
    if (size > 0x7f800000) return 0x7fffffff;
    return bits < 0 ? -size : size;
}
static __device__ __forceinline__ int sort_key(__half v) { return sort_key(to_f32(v)); }
static __device__ __forceinline__ i64 sort_key(i64 v) { return v; }

template <typename KEY, typename TYPE>
static __device__ __forceinline__ void sort_pass(const TYPE* x, const i64* from, i64* to, const u64* dims, const u64* strides, const SortParams& p, u32 id) {
    u32 rest = id, pos = 0;
    u64 base = p.offset;
    for (u32 a = p.rank; a > 0; --a) {
        const u32 dim = (u32)dims[a - 1], quotient = rest / dim, c = rest - quotient * dim;
        rest = quotient;
        if (a - 1 == p.axis) pos = c; else base += c * strides[a - 1];
    }
    const u32 line = id - pos * p.out_stride, n = p.axis_len;
    const u32 start = pos & ~(2 * p.width - 1), mid = n - start < p.width ? n : start + p.width;
    const u32 end = n - mid < p.width ? n : mid + p.width;
    const bool left = pos < mid;
    u32 lo = left ? mid : start, hi = left ? end : mid;
    const u32 first = lo;
    // The first pass has nothing to read yet: position i holds element i.
    const i64 self = p.width == 1 ? (i64)pos : from[line + pos * p.out_stride];
    const KEY key = sort_key(x[base + (u64)self * p.stride]);
    while (lo < hi) {
        const u32 at = lo + (hi - lo) / 2;
        const i64 other = p.width == 1 ? (i64)at : from[line + at * p.out_stride];
        const KEY value = sort_key(x[base + (u64)other * p.stride]);
        const bool ahead = value == key ? !left : (value < key) != (p.descending != 0);
        if (ahead) lo = at + 1; else hi = at;
    }
    const u32 rank = left ? pos : pos - (mid - start);
    to[line + (rank + lo - first) * p.out_stride] = self;
}
#define ARG_SORT_KERNEL(TYPE, KEY, NAME) \
extern "C" __global__ void arg_sort_##NAME(const TYPE* x,const i64* from,i64* to,const u64* dims,const u64* strides,SortParams p,u32 begin,u32 count){ \
 u64 gid=global_id();if(gid<count)sort_pass<KEY>(x,from,to,dims,strides,p,begin+(u32)gid); \
}
ARG_SORT_KERNEL(__half, int, f16)
ARG_SORT_KERNEL(float, int, f32)
ARG_SORT_KERNEL(i64, i64, i64)

struct ConvParams {u64 n,ci,h,w,co,kh,kw,oh,ow,sh,sw,ph,pw,dh,dw;};
static __device__ __forceinline__ bool source_pos(u64 out,u64 window,u64 stride,u64 dilation,u64 pad,u64 size,u64* pos){u64 raw=out*stride+window*dilation;if(raw<pad)return false;*pos=raw-pad;return *pos<size;}
static __device__ __forceinline__ bool window_pos(u64 pos,u64 window,u64 stride,u64 dilation,u64 pad,u64 out_size,u64* out){u64 shifted=pos+pad,tap=window*dilation;if(shifted<tap)return false;u64 rel=shifted-tap;if(rel%stride!=0)return false;*out=rel/stride;return *out<out_size;}
static __device__ __forceinline__ bool window_range(u64 pos,u64 stride,u64 pad,u64 extent,u64 out_size,u64* lo,u64* hi){u64 shifted=pos+pad;*hi=shifted/stride;if(*hi>=out_size)*hi=out_size-1;*lo=0;if(shifted>=extent)*lo=(shifted-extent+stride)/stride;return *lo<=*hi;}

#define CONV_ARGS u64 pn,u64 pci,u64 ph,u64 pw,u64 pco,u64 pkh,u64 pkw,u64 poh,u64 pow,u64 psh,u64 psw,u64 pph,u64 ppw,u64 pdh,u64 pdw
#define CONV_INIT ConvParams p={pn,pci,ph,pw,pco,pkh,pkw,poh,pow,psh,psw,pph,ppw,pdh,pdw};
// A launch computes `len` elements of the output from `start` on, and the weight
// gradient of rows `first` to `last` of all output images, added on to what `out`
// holds if `resume` is set. With `repair` it only computes the elements that are NaN
// in `out`, or in `product`, and leaves or copies the others.
//
// The pooling kernels also go on from what `out` holds if `resume` is set, with rows
// `first` to `last` of the window, or of the windows over an element. The gradient of
// max pooling gets the position in the image that won each window from `pool_argmax`,
// rather than look for it again for every element under the window.
static __device__ __forceinline__ float lowest(float) { return -INFINITY; }
static __device__ __forceinline__ i64 lowest(i64) { return INT64_MIN; }
#define CONV_KERNELS(TYPE,ACC,NAME,TO,FROM,ADD,MUL,DIV) \
extern "C" __global__ void conv2d_##NAME(const TYPE* x,const TYPE* w,TYPE* out,const u64* xs,u64 xo,const u64* ws,u64 wo,CONV_ARGS,u64 len,u64 start,u32 repair){CONV_INIT u64 gid=global_id();if(gid>=len)return;gid+=start;if(repair&&!value_nan(TO(out[gid])))return;u64 ow=gid%p.ow,t=gid/p.ow,oh=t%p.oh;t/=p.oh;u64 oc=t%p.co,b=t/p.co;ACC acc=(ACC)0;for(u64 ic=0;ic<p.ci;ic++)for(u64 kh=0;kh<p.kh;kh++){u64 ih;if(!source_pos(oh,kh,p.sh,p.dh,p.ph,p.h,&ih))continue;for(u64 kw=0;kw<p.kw;kw++){u64 iw;if(source_pos(ow,kw,p.sw,p.dw,p.pw,p.w,&iw))acc=ADD(acc,MUL(TO(x[xo+b*xs[0]+ic*xs[1]+ih*xs[2]+iw*xs[3]]),TO(w[wo+oc*ws[0]+ic*ws[1]+kh*ws[2]+kw*ws[3]])));}}out[gid]=FROM(acc);} \
extern "C" __global__ void pool_##NAME(const TYPE* x,TYPE* out,const u64* xs,u64 xo,CONV_ARGS,u64 len,u64 start,u32 op,u64 first,u64 last,u32 resume){CONV_INIT u64 gid=global_id();if(gid>=len)return;gid+=start;u64 ow=gid%p.ow,t=gid/p.ow,oh=t%p.oh;t/=p.oh;u64 c=t%p.ci,b=t/p.ci;ACC acc=resume?TO(out[gid]):(op==0?lowest((ACC)0):(ACC)0);for(u64 kh=first;kh<last;kh++){u64 ih;if(!source_pos(oh,kh,p.sh,1,p.ph,p.h,&ih))continue;for(u64 kw=0;kw<p.kw;kw++){u64 iw;if(!source_pos(ow,kw,p.sw,1,p.pw,p.w,&iw))continue;ACC v=TO(x[xo+b*xs[0]+c*xs[1]+ih*xs[2]+iw*xs[3]]);if(op==1)acc=ADD(acc,v);else if(!value_nan(acc)&&(value_nan(v)||v>acc))acc=v;}}if(op==1&&last==p.kh)acc=DIV(acc,(ACC)(p.kh*p.kw));out[gid]=FROM(acc);} \
extern "C" __global__ void pool_argmax_##NAME(const TYPE* x,i64* out,const u64* xs,u64 xo,CONV_ARGS,u64 len,u64 start,u64 first,u64 last,u32 resume){CONV_INIT u64 gid=global_id();if(gid>=len)return;gid+=start;u64 ow=gid%p.ow,t=gid/p.ow,oh=t%p.oh;t/=p.oh;u64 base=xo+(t/p.ci)*xs[0]+(t%p.ci)*xs[1];i64 best=resume?out[gid]:-1;ACC peak=best<0?(ACC)0:TO(x[base+((u64)best/p.w)*xs[2]+((u64)best%p.w)*xs[3]]);for(u64 kh=first;kh<last;kh++){u64 ih;if(!source_pos(oh,kh,p.sh,1,p.ph,p.h,&ih))continue;for(u64 kw=0;kw<p.kw;kw++){u64 iw;if(!source_pos(ow,kw,p.sw,1,p.pw,p.w,&iw))continue;ACC v=TO(x[base+ih*xs[2]+iw*xs[3]]);if(best<0||(!value_nan(peak)&&(value_nan(v)||v>peak))){peak=v;best=(i64)(ih*p.w+iw);}}}out[gid]=best;} \
extern "C" __global__ void conv_input_grad_##NAME(const TYPE* g,const TYPE* w,TYPE* out,const u64* gs,u64 go,const u64* ws,u64 wo,CONV_ARGS,u64 len,u64 start,u32 repair){CONV_INIT u64 gid=global_id();if(gid>=len)return;gid+=start;if(repair&&!value_nan(TO(out[gid])))return;u64 iw=gid%p.w,t=gid/p.w,ih=t%p.h;t/=p.h;u64 ic=t%p.ci,b=t/p.ci;ACC acc=(ACC)0;for(u64 kh=0;kh<p.kh;kh++){u64 oh;if(!window_pos(ih,kh,p.sh,p.dh,p.ph,p.oh,&oh))continue;for(u64 kw=0;kw<p.kw;kw++){u64 ow;if(!window_pos(iw,kw,p.sw,p.dw,p.pw,p.ow,&ow))continue;for(u64 oc=0;oc<p.co;oc++)acc=ADD(acc,MUL(TO(g[go+b*gs[0]+oc*gs[1]+oh*gs[2]+ow*gs[3]]),TO(w[wo+oc*ws[0]+ic*ws[1]+kh*ws[2]+kw*ws[3]])));}}out[gid]=FROM(acc);} \
extern "C" __global__ void conv_weight_grad_##NAME(const TYPE* g,const TYPE* x,TYPE* out,const u64* gs,u64 go,const u64* xs,u64 xo,CONV_ARGS,u64 len,u64 first,u64 last,u32 resume,const TYPE* product,u32 repair){CONV_INIT u64 gid=global_id();if(gid>=len)return;if(repair&&!value_nan(TO(product[gid]))){out[gid]=product[gid];return;}u64 kw=gid%p.kw,t=gid/p.kw,kh=t%p.kh;t/=p.kh;u64 ic=t%p.ci,oc=t/p.ci;ACC acc=resume?TO(out[gid]):(ACC)0;for(u64 row=first;row<last;row++){u64 b=row/p.oh,oh=row%p.oh,ih;if(!source_pos(oh,kh,p.sh,p.dh,p.ph,p.h,&ih))continue;for(u64 ow=0;ow<p.ow;ow++){u64 iw;if(source_pos(ow,kw,p.sw,p.dw,p.pw,p.w,&iw))acc=ADD(acc,MUL(TO(g[go+b*gs[0]+oc*gs[1]+oh*gs[2]+ow*gs[3]]),TO(x[xo+b*xs[0]+ic*xs[1]+ih*xs[2]+iw*xs[3]])));}}out[gid]=FROM(acc);} \
extern "C" __global__ void pool_backward_##NAME(const TYPE* g,const i64* winners,TYPE* out,const u64* gs,u64 go,CONV_ARGS,u64 len,u64 start,u32 op,u64 first,u64 last,u32 resume){CONV_INIT u64 gid=global_id();if(gid>=len)return;gid+=start;u64 iw=gid%p.w,t=gid/p.w,ih=t%p.h;t/=p.h;u64 c=t%p.ci,b=t/p.ci;ACC acc=resume?TO(out[gid]):(ACC)0;u64 ohlo,ohhi,owlo,owhi;if(window_range(ih,p.sh,p.ph,p.kh,p.oh,&ohlo,&ohhi)&&window_range(iw,p.sw,p.pw,p.kw,p.ow,&owlo,&owhi))for(u64 oh=ohlo+first;oh<=ohhi&&oh<ohlo+last;oh++)for(u64 ow=owlo;ow<=owhi;ow++){if(op==0&&winners[(t*p.oh+oh)*p.ow+ow]!=(i64)(ih*p.w+iw))continue;ACC v=TO(g[go+b*gs[0]+c*gs[1]+oh*gs[2]+ow*gs[3]]);acc=ADD(acc,op==1?DIV(v,(ACC)(p.kh*p.kw)):v);}out[gid]=FROM(acc);}
CONV_KERNELS(__half,float,f16,to_f32,from_f16,FLOAT_ADD,FLOAT_MUL,FLOAT_DIV)
CONV_KERNELS(float,float,f32,to_f32,from_f32,FLOAT_ADD,FLOAT_MUL,FLOAT_DIV)
CONV_KERNELS(i64,i64,i64,to_i64,from_i64,INT_ADD,INT_MUL,INT_DIV)


// Convolution and both of its gradients as the same product, with `rhs` unfolded
// while it is packed rather than into a buffer of its own. See `ConvProduct` in
// conv_product.rs for the three products.
//
// A row of the unfolded matrix is `(outer, y, x)` on `depth_grid`, a column
// `(outer, y, x)` on `col_grid`, and together they read
// `(origin + y * depth_step + y' * col_step) / divisor` of the image, or zero if
// that is outside or not whole.
struct ConvProduct {
    u64 lhs_offset, rhs_offset, rhs_batch;
    u32 lhs_row, lhs_outer, rhs_depth, rhs_col, rhs_y, rhs_x;
    u32 m, k, n, split;
    u32 depth_grid[2], col_grid[2];
    int depth_step[2], col_step[2], origin[2], size[2], divisor[2];
};

// Taking an index apart is slow, so the threads share that as well: `cols` holds what
// a column adds to the place in the image and to `y` and `x`, and `depths` the same
// for a row of the tile, and in `w` its place in `lhs`. Without a divisor the place is
// complete, and otherwise it lacks `y` and `x`.
template <typename TYPE>
struct Unfolded {
    const TYPE *lhs, *rhs;
    const ConvProduct& p;
    int4 *cols, *depths;
    u32 first, thread;
    bool strided, next;

    __device__ __forceinline__ int4 place(u32 outer, int y, int x) const {
        const u32 at = strided ? outer : outer + (u32)y * p.rhs_y + (u32)x * p.rhs_x;
        return make_int4((int)at, y, x, 0);
    }

    // `next` is whether neighbours in depth are neighbours in the image, as they are
    // for the weight gradient, and otherwise columns are.
    __device__ __forceinline__ Unfolded(const TYPE* a, const TYPE* b, const ConvProduct& plan, int4* c, int4* d, u32 from, u32 col, bool along)
        : lhs(a), rhs(b), p(plan), cols(c), depths(d), first(from), thread(threadIdx.y * blockDim.x + threadIdx.x),
          strided(plan.divisor[0] != 1 || plan.divisor[1] != 1), next(along) {
        for (u32 c = thread; c < blockDim.x * GEMM_EDGE; c += blockDim.x * blockDim.y) {
            const u32 at = col + c, area = p.col_grid[0] * p.col_grid[1], outer = at / area, rest = at - outer * area;
            cols[c] = place(outer * p.rhs_col, p.origin[0] + (int)(rest / p.col_grid[1]) * p.col_step[0],
                                 p.origin[1] + (int)(rest % p.col_grid[1]) * p.col_step[1]);
        }
    }

    __device__ __forceinline__ void pack_tiles(float* left, float* right, u32 row, u32 m, u32 q, u32 k, u32 col, u32 n) const {
        if (thread < GEMM_DEPTH) {
            const u32 at = first + q + thread, area = p.depth_grid[0] * p.depth_grid[1], outer = at / area, rest = at - outer * area;
            int4 depth = place(outer * p.rhs_depth, (int)(rest / p.depth_grid[1]) * p.depth_step[0],
                               (int)(rest % p.depth_grid[1]) * p.depth_step[1]);
            depth.w = (int)(outer * p.lhs_outer + rest);
            depths[thread] = depth;
        }
        __syncthreads();
        const Share share(true, blockDim.y * GEMM_EDGE, 0);
        pack(left, share, lhs, (row + share.line) * p.lhs_row + (u32)depths[share.depth].w,
             share.line_step * p.lhs_row, inside(share, m - min(m, row), k - q));
        for (u32 part = 0; part < Share::parts(next, blockDim.x * GEMM_EDGE); ++part)
            unfold(right, Share(next, blockDim.x * GEMM_EDGE, part), n - min(n, col), k - q);
    }

    // What `pack` does, for `rhs`.
    __device__ __forceinline__ void unfold(float* tile, const Share& share, u32 lines, u32 left) const {
        const u32 count = inside(share, lines, left);
        u32 slot = share.depth * GEMM_SPAN + share.line;
        const u32 slot_step = share.depth_step * GEMM_SPAN + share.line_step;
        for (u32 done = 0; done < share.count; done += 8) {
            float value[8];
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                const int4 c = cols[share.line + (done + i) * share.line_step];
                const int4 d = depths[share.depth + (done + i) * share.depth_step];
                int y = c.y + d.y, x = c.z + d.z;
                u32 at = (u32)c.x + (u32)d.x;
                bool in = done + i < count;
                if (strided) {
                    in = in && y >= 0 && x >= 0 && y % p.divisor[0] == 0 && x % p.divisor[1] == 0;
                    y /= p.divisor[0];
                    x /= p.divisor[1];
                    at += (u32)y * p.rhs_y + (u32)x * p.rhs_x;
                }
                in = in && (u32)y < (u32)p.size[0] && (u32)x < (u32)p.size[1];
                const float v = to_f32(rhs[in ? at : 0]);
                value[i] = in ? v : 0.0f;
            }
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                tile[slot] = value[i];
                slot += slot_step;
            }
        }
    }
};

// Layers from `layer` on, and in each the columns from block `block` on.
#define CONV_GEMM_KERNEL(TYPE, OUT, NAME) \
extern "C" __global__ void conv_gemm_##NAME(const TYPE* lhs,const TYPE* rhs,OUT* out,const ConvProduct p,u32 layer,u32 block){ \
 __shared__ int4 cols[GEMM_SPAN], depths[GEMM_DEPTH]; \
 const u64 at=(u64)layer+blockIdx.z;const u32 col=(block+blockIdx.x)*blockDim.x*GEMM_EDGE,first=(u32)at*p.split; \
 Unfolded<TYPE> factors(lhs+p.lhs_offset,rhs+p.rhs_offset+at*p.rhs_batch,p,cols,depths,first,col,p.split!=0); \
 gemm(factors,out,p.m,p.split?min(p.split,p.k-first):p.k,p.n,col,at,false); \
}
CONV_GEMM_KERNEL(__half,__half,f16)
CONV_GEMM_KERNEL(float,float,f32)
CONV_GEMM_KERNEL(__half,float,f16_to_f32)

#define FUSED_FLOAT(TYPE,NAME,TO,FROM) \
extern "C" __global__ void softmax_##NAME(const TYPE* x,TYPE* out,const u64* d,const u64* s,u32 r,u64 off,u64 rows,u64 width){u64 row=global_id();if(row>=rows)return;u64 base=reduced_offset(row,d,s,r,r-1,off);float peak=-INFINITY;bool nan=false;for(u64 c=0;c<width;c++){float v=TO(x[base+c*s[r-1]]);nan|=isnan(v);peak=fmaxf(peak,v);}if(nan){for(u64 c=0;c<width;c++)out[row*width+c]=FROM(NAN);return;}if(peak==-INFINITY){for(u64 c=0;c<width;c++)out[row*width+c]=FROM(0);return;}float sum=0;for(u64 c=0;c<width;c++)sum+=expf(TO(x[base+c*s[r-1]])-peak);for(u64 c=0;c<width;c++)out[row*width+c]=FROM(expf(TO(x[base+c*s[r-1]])-peak)/sum);} \
extern "C" __global__ void layer_norm_##NAME(const TYPE* x,const TYPE* w,const TYPE* b,TYPE* out,float* xhat,float* invout,const u64* xd,const u64* xs,u32 xr,u64 xo,const u64* ws,u64 woff,const u64* bs,u64 boff,u64 rows,u64 width,float eps,u32 save){u64 row=global_id();if(row>=rows)return;u64 base=reduced_offset(row,xd,xs,xr,xr-1,xo);float mean=0;for(u64 c=0;c<width;c++)mean+=TO(x[base+c*xs[xr-1]]);mean/=(float)width;float var=0;for(u64 c=0;c<width;c++){float z=TO(x[base+c*xs[xr-1]])-mean;var+=z*z;}float inv=rsqrtf(var/(float)width+eps);if(save)invout[row]=inv;for(u64 c=0;c<width;c++){float z=(TO(x[base+c*xs[xr-1]])-mean)*inv;if(save)xhat[row*width+c]=z;out[row*width+c]=FROM(z*TO(w[woff+c*ws[0]])+TO(b[boff+c*bs[0]]));}} \
extern "C" __global__ void layer_norm_backward_##NAME(const TYPE* g,const float* xhat,const float* inv,const TYPE* w,TYPE* out,const u64* gd,const u64* gs,u32 gr,u64 go,const u64* hd,const u64* hs,u32 hr,u64 ho,const u64* id,const u64* is,u32 ir,u64 io,const u64* ws,u64 wo,u64 rows,u64 width){u64 row=global_id();if(row>=rows)return;u64 gb=reduced_offset(row,gd,gs,gr,gr-1,go),gc=gs[gr-1],hb=reduced_offset(row,hd,hs,hr,hr-1,ho),hc=hs[hr-1],wc=ws[0];float sum=0,sumh=0;for(u64 c=0;c<width;c++){float dy=TO(g[gb+c*gc])*TO(w[wo+c*wc]),h=xhat[hb+c*hc];sum+=dy;sumh+=dy*h;}float iv=inv[view_offset(row,id,is,ir,io)];for(u64 c=0;c<width;c++){float dy=TO(g[gb+c*gc])*TO(w[wo+c*wc]),h=xhat[hb+c*hc];out[row*width+c]=FROM(iv*(dy-(sum+h*sumh)/(float)width));}}
FUSED_FLOAT(__half,f16,to_f32,from_f16)
FUSED_FLOAT(float,f32,to_f32,from_f32)

// Every thread of a block of 256 gets the reduction of all of their values. The last
// barrier keeps the next reduction, which reuses `warp`, from overwriting the
// result before the slowest thread has read it.
static __device__ __forceinline__ float block_sum(float value) {
    __shared__ float warp[8];
    for (u32 delta=16;delta>0;delta>>=1) value+=__shfl_down_sync(0xffffffffu,value,delta);
    if ((threadIdx.x&31)==0) warp[threadIdx.x>>5]=value;
    __syncthreads();
    value=threadIdx.x<8?warp[threadIdx.x]:0.0f;
    if (threadIdx.x<32) for (u32 delta=16;delta>0;delta>>=1) value+=__shfl_down_sync(0xffffffffu,value,delta);
    if (threadIdx.x==0) warp[0]=value;
    __syncthreads();
    float result = warp[0];
    __syncthreads();
    return result;
}
static __device__ __forceinline__ float block_max(float value) {
    __shared__ float warp[8];
    for (u32 delta=16;delta>0;delta>>=1) value=fmaxf(value,__shfl_down_sync(0xffffffffu,value,delta));
    if ((threadIdx.x&31)==0) warp[threadIdx.x>>5]=value;
    __syncthreads();
    value=threadIdx.x<8?warp[threadIdx.x]:-INFINITY;
    if (threadIdx.x<32) for (u32 delta=16;delta>0;delta>>=1) value=fmaxf(value,__shfl_down_sync(0xffffffffu,value,delta));
    if (threadIdx.x==0) warp[0]=value;
    __syncthreads();
    float result = warp[0];
    __syncthreads();
    return result;
}
static __device__ __forceinline__ float block_min(float value) {
    __shared__ float warp[8];
    for (u32 delta=16;delta>0;delta>>=1) value=fminf(value,__shfl_down_sync(0xffffffffu,value,delta));
    if ((threadIdx.x&31)==0) warp[threadIdx.x>>5]=value;
    __syncthreads();
    value=threadIdx.x<8?warp[threadIdx.x]:INFINITY;
    if (threadIdx.x<32) for (u32 delta=16;delta>0;delta>>=1) value=fminf(value,__shfl_down_sync(0xffffffffu,value,delta));
    if (threadIdx.x==0) warp[0]=value;
    __syncthreads();
    float result = warp[0];
    __syncthreads();
    return result;
}

// The threads that share a row: a warp for one of up to 256 elements, which can add up
// in its registers without waiting at a barrier, and otherwise a whole block.
struct Team {
    u32 lane, lanes;
    u64 row;
    __device__ __forceinline__ Team(u32 size) : lanes(size) {
        const bool warp = size == 32;
        lane = warp ? threadIdx.x & 31 : threadIdx.x;
        row = warp ? (u64)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5) : blockIdx.x;
    }
    __device__ __forceinline__ float sum(float value) const {
        if (lanes != 32) return block_sum(value);
        for (u32 delta=16;delta>0;delta>>=1) value+=__shfl_down_sync(0xffffffffu,value,delta);
        return __shfl_sync(0xffffffffu,value,0);
    }
    __device__ __forceinline__ float max(float value) const {
        if (lanes != 32) return block_max(value);
        for (u32 delta=16;delta>0;delta>>=1) value=fmaxf(value,__shfl_down_sync(0xffffffffu,value,delta));
        return __shfl_sync(0xffffffffu,value,0);
    }
    __device__ __forceinline__ float min(float value) const {
        if (lanes != 32) return block_min(value);
        for (u32 delta=16;delta>0;delta>>=1) value=fminf(value,__shfl_down_sync(0xffffffffu,value,delta));
        return __shfl_sync(0xffffffffu,value,0);
    }
};

#define PARALLEL_FLOAT(TYPE,NAME,TO,FROM) \
extern "C" __global__ void reduce_parallel_##NAME(const TYPE* x,TYPE* out,const u64* d,const u64* s,u32 r,u64 off,u64 out_len,u32 axis,u32 op,u32 lanes){const Team team(lanes);const u64 row=team.row;if(row>=out_len)return;u64 n=d[axis],base=reduced_offset(row,d,s,r,axis,off);float acc=op<2?0.0f:(op==2?-INFINITY:INFINITY),nan=0.0f;for(u64 i=team.lane;i<n;i+=team.lanes){float v=TO(x[base+i*s[axis]]);nan+=isnan(v)?1.0f:0.0f;if(op<2)acc+=v;else if(op==2)acc=fmaxf(acc,v);else acc=fminf(acc,v);}nan=team.sum(nan);acc=op<2?team.sum(acc):(op==2?team.max(acc):team.min(acc));if(team.lane==0){float v=nan>0.0f?NAN:acc;if(op==1)v/=(float)n;out[row]=FROM(v);}} \
extern "C" __global__ void softmax_parallel_##NAME(const TYPE* x,TYPE* out,const u64* d,const u64* s,u32 r,u64 off,u64 rows,u64 width,u32 lanes){const Team team(lanes);const u64 row=team.row;if(row>=rows)return;u64 base=reduced_offset(row,d,s,r,r-1,off);float peak=-INFINITY,nan=0.0f;for(u64 c=team.lane;c<width;c+=team.lanes){float v=TO(x[base+c*s[r-1]]);nan+=isnan(v)?1.0f:0.0f;peak=fmaxf(peak,v);}peak=team.max(peak);nan=team.sum(nan);float sum=0.0f;if(nan==0.0f&&peak!=-INFINITY)for(u64 c=team.lane;c<width;c+=team.lanes)sum+=expf(TO(x[base+c*s[r-1]])-peak);sum=team.sum(sum);for(u64 c=team.lane;c<width;c+=team.lanes)out[row*width+c]=nan>0.0f?FROM(NAN):(peak==-INFINITY?FROM(0.0f):FROM(expf(TO(x[base+c*s[r-1]])-peak)/sum));} \
extern "C" __global__ void layer_norm_parallel_##NAME(const TYPE* x,const TYPE* w,const TYPE* b,TYPE* out,float* xhat,float* invout,const u64* xd,const u64* xs,u32 xr,u64 xo,const u64* ws,u64 woff,const u64* bs,u64 boff,u64 rows,u64 width,float eps,u32 save,u32 lanes){const Team team(lanes);const u64 row=team.row;if(row>=rows)return;u64 base=reduced_offset(row,xd,xs,xr,xr-1,xo);float sum=0.0f;for(u64 c=team.lane;c<width;c+=team.lanes)sum+=TO(x[base+c*xs[xr-1]]);float mean=team.sum(sum)/(float)width,var=0.0f;for(u64 c=team.lane;c<width;c+=team.lanes){float z=TO(x[base+c*xs[xr-1]])-mean;var+=z*z;}float inv=rsqrtf(team.sum(var)/(float)width+eps);if(save&&team.lane==0)invout[row]=inv;for(u64 c=team.lane;c<width;c+=team.lanes){float z=(TO(x[base+c*xs[xr-1]])-mean)*inv;if(save)xhat[row*width+c]=z;out[row*width+c]=FROM(z*TO(w[woff+c*ws[0]])+TO(b[boff+c*bs[0]]));}} \
extern "C" __global__ void layer_norm_backward_parallel_##NAME(const TYPE* g,const float* xhat,const float* inv,const TYPE* w,TYPE* out,const u64* gd,const u64* gs,u32 gr,u64 go,const u64* hd,const u64* hs,u32 hr,u64 ho,const u64* id,const u64* is,u32 ir,u64 io,const u64* ws,u64 wo,u64 rows,u64 width,u32 lanes){const Team team(lanes);const u64 row=team.row;if(row>=rows)return;u64 gb=reduced_offset(row,gd,gs,gr,gr-1,go),gc=gs[gr-1],hb=reduced_offset(row,hd,hs,hr,hr-1,ho),hc=hs[hr-1],wc=ws[0];float sum=0.0f,sumh=0.0f;for(u64 c=team.lane;c<width;c+=team.lanes){float dy=TO(g[gb+c*gc])*TO(w[wo+c*wc]),h=xhat[hb+c*hc];sum+=dy;sumh+=dy*h;}sum=team.sum(sum);sumh=team.sum(sumh);float iv=inv[view_offset(row,id,is,ir,io)];for(u64 c=team.lane;c<width;c+=team.lanes){float dy=TO(g[gb+c*gc])*TO(w[wo+c*wc]),h=xhat[hb+c*hc];out[row*width+c]=FROM(iv*(dy-(sum+h*sumh)/(float)width));}}
PARALLEL_FLOAT(__half,f16,to_f32,from_f16)
PARALLEL_FLOAT(float,f32,to_f32,from_f32)

struct Sgd {float v[3];};
struct Adam {float v[8];};
#define OPT_KERNELS(TYPE,NAME,TO,FROM) \
extern "C" __global__ void sgd_##NAME(const TYPE* p,const TYPE* g,const float* vin,TYPE* pout,float* vout,u64 len,Sgd hp,u32 hasv,u32 usem){u64 gid=global_id();if(gid>=len)return;float pv=TO(p[gid]),grad=TO(g[gid])+hp.v[2]*pv,dir=hasv?hp.v[1]*vin[gid]+grad:grad;if(usem)vout[gid]=dir;pout[gid]=FROM(pv-hp.v[0]*dir);} \
extern "C" __global__ void adam_##NAME(const TYPE* p,const TYPE* g,const float* mi,const float* vi,TYPE* po,float* mo,float* vo,u64 len,Adam hp){u64 gid=global_id();if(gid>=len)return;const float* h=hp.v;float pv=TO(p[gid]),grad=TO(g[gid]);bool dec=h[7]==1.0f;if(!dec)grad+=h[4]*pv;float m=h[1]*mi[gid]+(1-h[1])*grad,v=h[2]*vi[gid]+(1-h[2])*grad*grad,next=dec?pv*(1-h[0]*h[4]):pv;next-=h[0]*(m/h[5])/(sqrtf(v/h[6])+h[3]);po[gid]=FROM(next);mo[gid]=m;vo[gid]=v;}
OPT_KERNELS(__half,f16,to_f32,from_f16)
OPT_KERNELS(float,f32,to_f32,from_f32)
