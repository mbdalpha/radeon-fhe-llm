// Negacyclic NTT in Lattigo's bit-reversed coefficient order.
#define NTT_TILE 256

inline ulong montgomery_product(ulong value, ulong root, ulong modulus, ulong inverse) {
    ulong product = mul_hi(value, root) - mul_hi((value * root) * inverse, modulus) + modulus;
    return product >= modulus ? product - modulus : product;
}

inline ulong add_mod(ulong a, ulong b, ulong modulus) {
    ulong sum = a + b;
    return sum >= modulus ? sum - modulus : sum;
}

__kernel void ntt_stage(__global ulong *values,
                        __global const ulong *roots,
                        __global const ulong *moduli,
                        __global const ulong *inverses,
                        __global const uint *row_limbs,
                        uint degree, uint distance) {
    size_t index = get_global_id(0);
    uint row = index / (degree / 2);
    uint butterfly = index % (degree / 2);
    uint group = butterfly / distance;
    size_t first = (size_t)row * degree + 2 * group * distance + butterfly % distance;
    uint limb = row_limbs[row];
    ulong modulus = moduli[limb];
    ulong root = roots[(size_t)limb * degree + degree / (2 * distance) + group];
    ulong u = values[first];
    ulong v = montgomery_product(values[first + distance], root, modulus, inverses[limb]);
    values[first] = add_mod(u, v, modulus);
    values[first + distance] = add_mod(u, modulus - v, modulus);
}

// Each group evaluates the final eight stages while its tile is in local memory.
__kernel void ntt_tail(__global ulong *values,
                       __global const ulong *roots,
                       __global const ulong *moduli,
                       __global const ulong *inverses,
                       __global const uint *row_limbs,
                       uint degree) {
    size_t tile = get_group_id(0);
    uint row = tile / (degree / NTT_TILE);
    uint offset = (tile % (degree / NTT_TILE)) * NTT_TILE;
    size_t start = (size_t)row * degree + offset;
    uint lane = get_local_id(0);
    uint limb = row_limbs[row];
    ulong modulus = moduli[limb], inverse = inverses[limb];
    __local ulong scratch[NTT_TILE];
    scratch[lane] = values[start + lane];
    scratch[lane + NTT_TILE / 2] = values[start + lane + NTT_TILE / 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint distance = NTT_TILE / 2; distance != 0; distance >>= 1) {
        uint group = lane / distance;
        uint first = 2 * group * distance + lane % distance;
        uint root_index = degree / (2 * distance) + offset / (2 * distance) + group;
        ulong u = scratch[first];
        ulong v = montgomery_product(scratch[first + distance],
            roots[(size_t)limb * degree + root_index], modulus, inverse);
        scratch[first] = add_mod(u, v, modulus);
        scratch[first + distance] = add_mod(u, modulus - v, modulus);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    values[start + lane] = scratch[lane];
    values[start + lane + NTT_TILE / 2] = scratch[lane + NTT_TILE / 2];
}
