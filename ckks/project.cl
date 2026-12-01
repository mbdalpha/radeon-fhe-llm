// Coefficients are in CKKS NTT order. Ciphertexts are in normal modular
// representation and encoded diagonals are in Montgomery representation.
__kernel void project(__global const ulong *rotations,
                      __global const ulong *diagonals,
                      __global const ulong *moduli,
                      __global const ulong *inverses,
                      __global ulong *result,
                      uint degree, uint limbs, uint baby_count, uint diagonal_degree) {
    size_t i = get_global_id(0);
    uint limb = (i / degree) % limbs;
    size_t poly_words = (size_t)degree * limbs;
    size_t diagonal_words = (size_t)diagonal_degree * limbs;
    size_t diagonal_i = (size_t)limb * diagonal_degree + (i % degree) / (degree / diagonal_degree);
    ulong q = moduli[limb], q_inv = inverses[limb];
    ulong sum = 0;
    for (uint baby = 0; baby < baby_count; ++baby) {
        ulong x = rotations[(size_t)baby * (2 * poly_words) + i];
        ulong w = diagonals[(size_t)baby * diagonal_words + diagonal_i];
        ulong term = mul_hi(x, w) - mul_hi((x * w) * q_inv, q) + q;
        term -= term >= q ? q : 0;
        sum += term;
        sum -= sum >= q ? q : 0;
    }
    result[i] = sum;
}
