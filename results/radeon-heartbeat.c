#define _POSIX_C_SOURCE 200809L
#include "opencl.h"
#include <inttypes.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

static volatile sig_atomic_t stopping;

static void stop(int unused) {
    (void)unused;
    stopping = 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s GPU-NAME\n", argv[0]);
        return 2;
    }

    // Use the benchmark's input, kernel, and readback path with two words.
    static const char kernel[] =
        "__kernel void project(__global const ulong *rotations, "
        "__global const ulong *diagonals, __global const ulong *moduli, "
        "__global const ulong *inverses, __global ulong *output, "
        "uint degree, uint limbs, uint babies, uint diagonal_degree) {\n"
        "    size_t index = get_global_id(0);\n"
        "    output[index] = rotations[index] + diagonals[0];\n"
        "}\n";
    char error[4096] = {0};
    ProjectionGPU *gpu = projection_open(argv[1], kernel, 1, 1, 1, 1, error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    const uint64_t rotations[] = {17, 42};
    const uint64_t unused[] = {0};
    int status = projection_inputs(gpu, rotations, unused, unused);
    if (status != 0) {
        fprintf(stderr, "initialize heartbeat inputs failed with OpenCL %d\n", status);
        projection_close(gpu);
        return 1;
    }

    signal(SIGINT, stop);
    signal(SIGTERM, stop);
    const struct timespec delay = {2, 0};
    for (uint64_t tick = 1; tick <= 720 && !stopping; ++tick) {
        uint64_t result[2];
        status = projection_group(gpu, &tick, result);
        if (status != 0 || result[0] != tick + rotations[0] || result[1] != tick + rotations[1]) {
            fprintf(stderr, "heartbeat tick %" PRIu64 " returned an invalid result or OpenCL status %d\n",
                    tick, status);
            projection_close(gpu);
            return 1;
        }
        printf("%" PRIu64 "\n", tick);
        fflush(stdout);
        nanosleep(&delay, NULL);
    }
    projection_close(gpu);
    return 0;
}
