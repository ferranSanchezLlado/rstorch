// Compiles kernels.cu to PTX with NVRTC, which needs neither a CUDA toolkit nor
// a host compiler for the kernels. See README.md.
//
// usage: ptxgen <kernels.cu> <kernels.ptx> -I<shim> -I<cudart include> [NVRTC options...]
#include <nvrtc.h>
#include <stdio.h>
#include <stdlib.h>

static char *slurp(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) { perror(path); exit(2); }
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *text = malloc(size + 1);
    if (!text || fread(text, 1, size, file) != (size_t)size) { perror(path); exit(2); }
    text[size] = 0;
    fclose(file);
    return text;
}

// FNV-1a over everything but carriage returns, which a checkout may add. A test
// compares it with that of the source.
static unsigned long long fingerprint(const char *text) {
    unsigned long long hash = 0xcbf29ce484222325ULL;
    for (; *text; ++text)
        if (*text != '\r') hash = (hash ^ (unsigned char)*text) * 0x100000001b3ULL;
    return hash;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ptxgen <kernels.cu> <kernels.ptx> [NVRTC options...]\n");
        return 2;
    }
    const char *options[64] = {"--std=c++17", "--gpu-architecture=compute_60"};
    int count = 2;
    for (int i = 3; i < argc && count < 64; ++i) options[count++] = argv[i];

    char *source = slurp(argv[1]);
    nvrtcProgram program;
    nvrtcResult result = nvrtcCreateProgram(&program, source, "kernels.cu", 0, NULL, NULL);
    if (result == NVRTC_SUCCESS) {
        result = nvrtcCompileProgram(program, count, options);
        size_t size = 0;
        nvrtcGetProgramLogSize(program, &size);
        char *log = malloc(size + 1);
        if (size > 1 && nvrtcGetProgramLog(program, log) == NVRTC_SUCCESS) fprintf(stderr, "%s\n", log);
    }
    if (result != NVRTC_SUCCESS) {
        fprintf(stderr, "ptxgen: %s\n", nvrtcGetErrorString(result));
        return 1;
    }

    size_t size = 0;
    nvrtcGetPTXSize(program, &size);
    char *ptx = malloc(size);
    nvrtcGetPTX(program, ptx);
    FILE *out = fopen(argv[2], "wb");
    if (!out) { perror(argv[2]); return 2; }
    fprintf(out, "// kernels.cu %016llx\n", fingerprint(source));
    fwrite(ptx, 1, size - 1, out);
    if (fclose(out)) { perror(argv[2]); return 2; }
    return 0;
}
