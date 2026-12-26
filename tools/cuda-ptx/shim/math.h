// NVRTC has no host headers. Its math functions are built in, so only the two
// macros are missing.
#ifndef INFINITY
#define INFINITY (__int_as_float(0x7f800000))
#endif
#ifndef NAN
#define NAN (__int_as_float(0x7fc00000))
#endif
