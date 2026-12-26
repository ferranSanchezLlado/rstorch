// The part of <stdint.h> that kernels.cu uses, for NVRTC, which has no host
// headers.
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#define UINT64_C(x) (x##ULL)
#define INT64_MAX (9223372036854775807LL)
#define INT64_MIN (-9223372036854775807LL - 1)
