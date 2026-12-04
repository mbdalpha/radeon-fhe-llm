#include "opencl.c"
#include <assert.h>

struct _cl_mem {
    size_t bytes;
    size_t written;
    unsigned char data[];
};

static cl_mem bindings[5];
static cl_uint dimensions[4];
static size_t allocations, live_buffers;
static cl_uint rejected_argument = 9;

CL_API_ENTRY cl_mem CL_API_CALL clCreateBuffer(cl_context context, cl_mem_flags flags,
        size_t bytes, void *host, cl_int *status) {
    cl_mem buffer = calloc(1, sizeof(*buffer) + bytes);
    assert(buffer != NULL);
    buffer->bytes = bytes;
    *status = CL_SUCCESS;
    ++allocations;
    ++live_buffers;
    return buffer;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseMemObject(cl_mem buffer) {
    assert(buffer != NULL && live_buffers > 0);
    free(buffer);
    --live_buffers;
    return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseKernel(cl_kernel kernel) { return CL_SUCCESS; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseProgram(cl_program program) { return CL_SUCCESS; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseCommandQueue(cl_command_queue queue) { return CL_SUCCESS; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseContext(cl_context context) { return CL_SUCCESS; }

CL_API_ENTRY cl_int CL_API_CALL clSetKernelArg(cl_kernel kernel, cl_uint index,
        size_t bytes, const void *value) {
    assert(index < 9);
    if (index == rejected_argument) return CL_INVALID_ARG_VALUE;
    if (index < 5) {
        assert(bytes == sizeof(cl_mem));
        memcpy(&bindings[index], value, bytes);
    } else {
        assert(bytes == sizeof(cl_uint));
        memcpy(&dimensions[index - 5], value, bytes);
    }
    return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clEnqueueWriteBuffer(cl_command_queue queue, cl_mem buffer,
        cl_bool blocking, size_t offset, size_t bytes, const void *data, cl_uint events,
        const cl_event *wait, cl_event *event) {
    assert(blocking && offset == 0 && bytes <= buffer->bytes);
    memcpy(buffer->data, data, bytes);
    buffer->written = bytes;
    return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clEnqueueNDRangeKernel(cl_command_queue queue, cl_kernel kernel,
        cl_uint dim, const size_t *offset, const size_t *global, const size_t *local,
        cl_uint events, const cl_event *wait, cl_event *event) {
    const size_t degree = dimensions[0], limbs = dimensions[1], babies = dimensions[2];
    const size_t poly_words = degree * limbs;
    assert(dim == 1 && *global == 2 * poly_words);
    assert(bindings[0]->written == babies * 2 * poly_words * sizeof(uint64_t));
    assert(bindings[1]->written == babies * limbs * dimensions[3] * sizeof(uint64_t));
    assert(bindings[2]->written == limbs * sizeof(uint64_t));
    assert(bindings[3]->written == limbs * sizeof(uint64_t));
    assert(bindings[4]->bytes >= *global * sizeof(uint64_t));
    /* Echo the first rotation so this checks dispatch and transfer bounds. */
    memcpy(bindings[4]->data, bindings[0]->data, *global * sizeof(uint64_t));
    bindings[4]->written = *global * sizeof(uint64_t);
    return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clEnqueueReadBuffer(cl_command_queue queue, cl_mem buffer,
        cl_bool blocking, size_t offset, size_t bytes, void *data, cl_uint events,
        const cl_event *wait, cl_event *event) {
    assert(blocking && offset == 0 && bytes == buffer->written);
    memcpy(data, buffer->data, bytes);
    return CL_SUCCESS;
}

static void check_shape(ProjectionGPU *gpu, unsigned limbs, unsigned babies,
        unsigned diagonal_degree, size_t allocation_total, size_t coefficient_words) {
    const size_t output_words = 2 * gpu->degree * limbs;
    const size_t rotation_words = output_words * babies;
    uint64_t rotations[rotation_words], output[output_words];
    uint64_t diagonals[babies * limbs * diagonal_degree], moduli[limbs], inverses[limbs];
    for (size_t i = 0; i < rotation_words; ++i) rotations[i] = output_words + i;
    memset(diagonals, 0, sizeof(diagonals));
    memset(moduli, 0, sizeof(moduli));
    memset(inverses, 0, sizeof(inverses));
    assert(projection_reconfigure(gpu, limbs, babies, diagonal_degree) == CL_SUCCESS);
    assert(projection_coefficient_capacity_bytes(gpu) == coefficient_words * sizeof(uint64_t));
    assert(allocations == allocation_total && live_buffers == 5);
    assert(projection_inputs(gpu, rotations, moduli, inverses) == CL_SUCCESS);
    assert(projection_group(gpu, diagonals, output) == CL_SUCCESS);
    assert(memcmp(rotations, output, sizeof(output)) == 0);
}

int main(void) {
    ProjectionGPU *gpu = calloc(1, sizeof(*gpu));
    assert(gpu != NULL);
    gpu->degree = 16;
    check_shape(gpu, 2, 4, 4, 5, 352);
    check_shape(gpu, 2, 4, 16, 6, 448);
    check_shape(gpu, 1, 1, 16, 6, 448);
    check_shape(gpu, 4, 1, 16, 9, 512);
    check_shape(gpu, 2, 4, 4, 9, 512);
    check_shape(gpu, 4, 1, 16, 9, 512);
    assert(projection_reconfigure(gpu, 4, 1, 3) == CL_INVALID_VALUE && allocations == 9);
    check_shape(gpu, 4, 1, 16, 9, 512);

    rejected_argument = 0;
    assert(projection_reconfigure(gpu, 8, 2, 16) == CL_INVALID_ARG_VALUE);
    assert(allocations == 10 && live_buffers == 5);
    rejected_argument = 7;
    assert(projection_reconfigure(gpu, 8, 2, 16) == CL_INVALID_ARG_VALUE);
    assert(allocations == 15 && live_buffers == 5);
    projection_close(gpu);
    assert(live_buffers == 0);
    puts("PASS: 7 transfers, 2 rejected binds, 15 allocations, no live buffers after close");
}
