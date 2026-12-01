#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "opencl.h"

struct ProjectionGPU {
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel kernel;
    cl_mem rotations, diagonals, moduli, inverses, output;
    cl_uint degree, limbs, babies;
    size_t poly_words, diagonal_words;
    char name[256];
};

void projection_close(ProjectionGPU *gpu) {
    if (!gpu) return;
    if (gpu->rotations) clReleaseMemObject(gpu->rotations);
    if (gpu->diagonals) clReleaseMemObject(gpu->diagonals);
    if (gpu->moduli) clReleaseMemObject(gpu->moduli);
    if (gpu->inverses) clReleaseMemObject(gpu->inverses);
    if (gpu->output) clReleaseMemObject(gpu->output);
    if (gpu->kernel) clReleaseKernel(gpu->kernel);
    if (gpu->program) clReleaseProgram(gpu->program);
    if (gpu->queue) clReleaseCommandQueue(gpu->queue);
    if (gpu->context) clReleaseContext(gpu->context);
    free(gpu);
}

static cl_device_id find_gpu(const char *selection) {
    cl_uint count;
    if (clGetPlatformIDs(0, NULL, &count) != CL_SUCCESS) return NULL;
    cl_platform_id *platforms = calloc(count, sizeof(*platforms));
    if (!platforms || clGetPlatformIDs(count, platforms, NULL) != CL_SUCCESS) {
        free(platforms);
        return NULL;
    }
    cl_device_id result = NULL;
    size_t matches = 0;
    for (cl_uint i = 0; i < count; ++i) {
        cl_uint n;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, NULL, &n) != CL_SUCCESS) continue;
        cl_device_id *devices = calloc(n, sizeof(*devices));
        if (devices && clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, n, devices, NULL) == CL_SUCCESS) {
            for (cl_uint j = 0; j < n; ++j) {
                char name[256];
                if (clGetDeviceInfo(devices[j], CL_DEVICE_NAME, sizeof(name), name, NULL) != CL_SUCCESS) continue;
                if (strstr(name, selection)) {
                    result = devices[j];
                    ++matches;
                }
            }
        }
        free(devices);
    }
    free(platforms);
    return matches == 1 ? result : NULL;
}

ProjectionGPU *projection_open(const char *selection, const char *source, unsigned degree,
        unsigned limbs, unsigned babies, unsigned diagonal_degree, char *error, size_t error_size) {
    cl_device_id device = find_gpu(selection);
    if (!device) {
        snprintf(error, error_size, "Expected one OpenCL GPU matching '%s'", selection);
        return NULL;
    }
    ProjectionGPU *gpu = calloc(1, sizeof(*gpu));
    if (!gpu) {
        snprintf(error, error_size, "Could not allocate OpenCL context wrapper");
        return NULL;
    }
    gpu->degree = degree;
    gpu->limbs = limbs;
    gpu->babies = babies;
    gpu->poly_words = (size_t)degree * limbs;
    gpu->diagonal_words = (size_t)diagonal_degree * limbs;
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(gpu->name), gpu->name, NULL);
    cl_int rc;
    gpu->context = clCreateContext(NULL, 1, &device, NULL, NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->queue = clCreateCommandQueue(gpu->context, device, 0, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->program = clCreateProgramWithSource(gpu->context, 1, &source, NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    rc = clBuildProgram(gpu->program, 1, &device, "-cl-std=CL1.2", NULL, NULL);
    if (rc != CL_SUCCESS) {
        if (clGetProgramBuildInfo(gpu->program, device, CL_PROGRAM_BUILD_LOG, error_size, error, NULL) != CL_SUCCESS)
            snprintf(error, error_size, "Could not build OpenCL kernel (%d)", rc);
        projection_close(gpu);
        return NULL;
    }
    gpu->kernel = clCreateKernel(gpu->program, "project", &rc);
    if (rc != CL_SUCCESS) goto fail;
    size_t poly = gpu->poly_words * sizeof(uint64_t);
    gpu->rotations = clCreateBuffer(gpu->context, CL_MEM_READ_ONLY, 2 * babies * poly, NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->diagonals = clCreateBuffer(gpu->context, CL_MEM_READ_ONLY, babies * gpu->diagonal_words * sizeof(uint64_t), NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->output = clCreateBuffer(gpu->context, CL_MEM_WRITE_ONLY, 2 * poly, NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->moduli = clCreateBuffer(gpu->context, CL_MEM_READ_ONLY, limbs * sizeof(uint64_t), NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->inverses = clCreateBuffer(gpu->context, CL_MEM_READ_ONLY, limbs * sizeof(uint64_t), NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    const cl_mem buffers[] = {gpu->rotations, gpu->diagonals, gpu->moduli, gpu->inverses, gpu->output};
    for (cl_uint i = 0; i < sizeof(buffers) / sizeof(*buffers); ++i) {
        rc = clSetKernelArg(gpu->kernel, i, sizeof(cl_mem), &buffers[i]);
        if (rc != CL_SUCCESS) goto fail;
    }
    const cl_uint sizes[] = {degree, limbs, babies, diagonal_degree};
    for (cl_uint i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
        rc = clSetKernelArg(gpu->kernel, 5 + i, sizeof(cl_uint), &sizes[i]);
        if (rc != CL_SUCCESS) goto fail;
    }
    return gpu;
fail:
    snprintf(error, error_size, "OpenCL initialization failed (%d)", rc);
    projection_close(gpu);
    return NULL;
}

static cl_int upload(ProjectionGPU *gpu, cl_mem destination, size_t words, const uint64_t *src) {
    return clEnqueueWriteBuffer(gpu->queue, destination, CL_TRUE, 0, words * sizeof(*src), src, 0, NULL, NULL);
}

int projection_inputs(ProjectionGPU *gpu, const uint64_t *rotations,
        const uint64_t *moduli, const uint64_t *inverses) {
    cl_int rc = upload(gpu, gpu->moduli, gpu->limbs, moduli);
    if (rc == CL_SUCCESS) rc = upload(gpu, gpu->inverses, gpu->limbs, inverses);
    if (rc == CL_SUCCESS) rc = upload(gpu, gpu->rotations, 2 * gpu->babies * gpu->poly_words, rotations);
    return rc;
}

int projection_group(ProjectionGPU *gpu, const uint64_t *diagonals, uint64_t *output) {
    cl_int rc = upload(gpu, gpu->diagonals, gpu->babies * gpu->diagonal_words, diagonals);
    if (rc != CL_SUCCESS) return rc;
    size_t global = 2 * gpu->poly_words;
    rc = clEnqueueNDRangeKernel(gpu->queue, gpu->kernel, 1, NULL, &global, NULL, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return rc;
    return clEnqueueReadBuffer(gpu->queue, gpu->output, CL_TRUE, 0, global * sizeof(*output), output, 0, NULL, NULL);
}

const char *projection_name(const ProjectionGPU *gpu) { return gpu->name; }

struct NTTGPU {
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel stage, tail;
    cl_mem values, roots, moduli, inverses, row_limbs;
    cl_uint degree, max_rows;
    char name[256];
};

void ntt_close(NTTGPU *gpu) {
    if (!gpu) return;
    const cl_mem buffers[] = {gpu->values, gpu->roots, gpu->moduli, gpu->inverses, gpu->row_limbs};
    for (size_t i = 0; i < sizeof(buffers) / sizeof(*buffers); ++i) {
        if (buffers[i]) clReleaseMemObject(buffers[i]);
    }
    if (gpu->stage) clReleaseKernel(gpu->stage);
    if (gpu->tail) clReleaseKernel(gpu->tail);
    if (gpu->program) clReleaseProgram(gpu->program);
    if (gpu->queue) clReleaseCommandQueue(gpu->queue);
    if (gpu->context) clReleaseContext(gpu->context);
    free(gpu);
}

NTTGPU *ntt_open(const char *selection, const char *source, unsigned degree, unsigned limbs,
        unsigned max_rows, const uint64_t *moduli, const uint64_t *inverses,
        const uint64_t *roots, char *error, size_t error_size) {
    cl_device_id device = find_gpu(selection);
    if (!device) {
        snprintf(error, error_size, "Expected one OpenCL GPU matching '%s'", selection);
        return NULL;
    }
    NTTGPU *gpu = calloc(1, sizeof(*gpu));
    if (!gpu) {
        snprintf(error, error_size, "Could not allocate OpenCL NTT wrapper");
        return NULL;
    }
    gpu->degree = degree;
    gpu->max_rows = max_rows;
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(gpu->name), gpu->name, NULL);
    cl_int rc;
    gpu->context = clCreateContext(NULL, 1, &device, NULL, NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->queue = clCreateCommandQueue(gpu->context, device, 0, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->program = clCreateProgramWithSource(gpu->context, 1, &source, NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    rc = clBuildProgram(gpu->program, 1, &device, "-cl-std=CL1.2", NULL, NULL);
    if (rc != CL_SUCCESS) {
        if (clGetProgramBuildInfo(gpu->program, device, CL_PROGRAM_BUILD_LOG, error_size, error, NULL) != CL_SUCCESS)
            snprintf(error, error_size, "Could not build OpenCL NTT kernels (%d)", rc);
        ntt_close(gpu);
        return NULL;
    }
    gpu->stage = clCreateKernel(gpu->program, "ntt_stage", &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->tail = clCreateKernel(gpu->program, "ntt_tail", &rc);
    if (rc != CL_SUCCESS) goto fail;
    size_t limb_bytes = (size_t)limbs * sizeof(uint64_t);
    gpu->values = clCreateBuffer(gpu->context, CL_MEM_READ_WRITE, (size_t)max_rows * degree * sizeof(uint64_t), NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->roots = clCreateBuffer(gpu->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, limb_bytes * degree, (void *)roots, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->moduli = clCreateBuffer(gpu->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, limb_bytes, (void *)moduli, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->inverses = clCreateBuffer(gpu->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, limb_bytes, (void *)inverses, &rc);
    if (rc != CL_SUCCESS) goto fail;
    gpu->row_limbs = clCreateBuffer(gpu->context, CL_MEM_READ_ONLY, (size_t)max_rows * sizeof(uint32_t), NULL, &rc);
    if (rc != CL_SUCCESS) goto fail;
    const cl_mem buffers[] = {gpu->values, gpu->roots, gpu->moduli, gpu->inverses, gpu->row_limbs};
    const cl_kernel kernels[] = {gpu->stage, gpu->tail};
    for (size_t k = 0; k < sizeof(kernels) / sizeof(*kernels); ++k) {
        for (cl_uint i = 0; i < sizeof(buffers) / sizeof(*buffers); ++i) {
            rc = clSetKernelArg(kernels[k], i, sizeof(cl_mem), &buffers[i]);
            if (rc != CL_SUCCESS) goto fail;
        }
        rc = clSetKernelArg(kernels[k], 5, sizeof(gpu->degree), &gpu->degree);
        if (rc != CL_SUCCESS) goto fail;
    }
    return gpu;
fail:
    snprintf(error, error_size, "OpenCL NTT initialization failed (%d)", rc);
    ntt_close(gpu);
    return NULL;
}

int ntt_forward(NTTGPU *gpu, uint64_t *values, const uint32_t *row_limbs, unsigned rows) {
    if (rows == 0 || rows > gpu->max_rows) return CL_INVALID_VALUE;
    size_t bytes = (size_t)rows * gpu->degree * sizeof(*values);
    cl_int rc = clEnqueueWriteBuffer(gpu->queue, gpu->values, CL_TRUE, 0, bytes, values, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return rc;
    rc = clEnqueueWriteBuffer(gpu->queue, gpu->row_limbs, CL_TRUE, 0, (size_t)rows * sizeof(*row_limbs), row_limbs, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return rc;
    size_t global = (size_t)rows * gpu->degree / 2;
    for (cl_uint distance = gpu->degree / 2; distance >= 256; distance >>= 1) {
        rc = clSetKernelArg(gpu->stage, 6, sizeof(distance), &distance);
        if (rc != CL_SUCCESS) return rc;
        rc = clEnqueueNDRangeKernel(gpu->queue, gpu->stage, 1, NULL, &global, NULL, 0, NULL, NULL);
        if (rc != CL_SUCCESS) return rc;
    }
    const size_t local = 128;
    rc = clEnqueueNDRangeKernel(gpu->queue, gpu->tail, 1, NULL, &global, &local, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return rc;
    return clEnqueueReadBuffer(gpu->queue, gpu->values, CL_TRUE, 0, bytes, values, 0, NULL, NULL);
}

const char *ntt_name(const NTTGPU *gpu) { return gpu->name; }
