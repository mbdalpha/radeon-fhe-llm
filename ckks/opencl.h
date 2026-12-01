#ifndef RADEON_CKKS_OPENCL_H
#define RADEON_CKKS_OPENCL_H
#include <stddef.h>
#include <stdint.h>

typedef struct ProjectionGPU ProjectionGPU;
ProjectionGPU *projection_open(const char *device, const char *source, unsigned degree,
        unsigned limbs, unsigned babies, unsigned diagonal_degree, char *error, size_t error_size);
int projection_inputs(ProjectionGPU *gpu, const uint64_t *rotations,
        const uint64_t *moduli, const uint64_t *inverses);
int projection_group(ProjectionGPU *gpu, const uint64_t *diagonals, uint64_t *output);
const char *projection_name(const ProjectionGPU *gpu);
void projection_close(ProjectionGPU *gpu);

typedef struct NTTGPU NTTGPU;
NTTGPU *ntt_open(const char *device, const char *source, unsigned degree,
        unsigned limbs, unsigned max_rows, const uint64_t *moduli, const uint64_t *inverses,
        const uint64_t *roots, char *error, size_t error_size);
int ntt_forward(NTTGPU *gpu, uint64_t *values, const uint32_t *row_limbs, unsigned rows);
const char *ntt_name(const NTTGPU *gpu);
void ntt_close(NTTGPU *gpu);
#endif
