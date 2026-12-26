# Rebuilding `kernels.ptx`

The CUDA backend ships `src/backend/cuda/kernels.ptx`, compiled from
`kernels.cu` next to it, so that building and running rstorch needs no CUDA
toolkit. Rebuild it after every change of `kernels.cu`, comments included: its
first line holds a hash of the source, and the test `the_ptx_is_built_from_the_kernels`
fails on every platform until the two match.

`ptxgen.c` does that with NVRTC, NVIDIA's run-time compiler. It needs no GPU, no
driver, no toolkit and no C++ compiler, only a C compiler for itself and two
archives from <https://developer.download.nvidia.com/compute/cuda/redist/>, which
the index `redistrib_11.5.1.json` there lists:

| Archive | SHA-256 |
| --- | --- |
| `cuda_nvrtc/windows-x86_64/cuda_nvrtc-windows-x86_64-11.5.119-archive.zip` | `e6c7312b4b8f678828dca2b2e29bd8a1afee83709885bffe0115743219e092ae` |
| `cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-11.5.117-archive.zip` | `02cd427306ada807c9a8a1f16dd34ddeb58f35c7932bcbe13e1ee2afa882332c` |
| `cuda_nvrtc/linux-x86_64/cuda_nvrtc-linux-x86_64-11.5.119-archive.tar.xz` | `78aa426f8d1bd6a309582268045e92d798dea84ab17b0e41bbf81ed4c6c51c37` |
| `cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-11.5.117-archive.tar.xz` | `c01bfcfca22063c99fd50122d39383433f4f789e021c7785cd555f59c2632a2c` |

`cuda_cudart` is only there for `cuda_fp16.h`. The headers in `shim/` stand in for
the two that a host compiler would bring.

Stay on 11.5. It writes PTX 7.5, which every driver since 495 loads. A driver
refuses PTX newer than itself, and NVRTC 12.9 for example writes 8.8.

From the root of the repository, with the archives unpacked as `nvrtc` and
`cudart`, on Linux:

```sh
cc -O1 -o ptxgen tools/cuda-ptx/ptxgen.c -Invrtc/include -Lnvrtc/lib -lnvrtc
LD_LIBRARY_PATH=nvrtc/lib ./ptxgen src/backend/cuda/kernels.cu \
    src/backend/cuda/kernels.ptx -Itools/cuda-ptx/shim -Icudart/include
```

and on Windows with MinGW, which links to the DLL directly:

```bat
gcc -O1 -o ptxgen.exe tools/cuda-ptx/ptxgen.c -Invrtc/include nvrtc/lib/nvrtc64_112_0.dll
copy nvrtc\lib\nvrtc64_112_0.dll .
copy nvrtc\lib\nvrtc-builtins64_115.dll .
ptxgen.exe src/backend/cuda/kernels.cu src/backend/cuda/kernels.ptx ^
    -Itools/cuda-ptx/shim -Icudart/include
```

The Windows commands made the file in the repository. The Linux ones have not been
tried.

With a CUDA 11.5 toolkit and a host compiler, `nvcc -ptx -arch=sm_60 -O3
--std=c++17` should compile the same source, which has not been tried either. Then
add the first line by hand: the failing test prints it. Keep `kernels.cu` free of
anything only one of the two accepts.

Run the CUDA tests on a GPU afterwards. CI only checks that the backend compiles.
