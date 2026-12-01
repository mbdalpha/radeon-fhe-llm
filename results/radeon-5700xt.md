# RX 5700 XT verification results

These runs use the public 405M-parameter FHE-SSM checkpoint and a Mesa Rusticl OpenCL driver. The test processes generate their keys locally and use public input fixtures. Error limits apply to these experiments.

## Two consecutive blocks and two tokens

Both blocks carried encrypted recurrent state into the second token. The second block used the first block's ciphertext directly. All 20,480 checked values passed across the two normalization sites, recurrent scan, time-mix residual, and block output. The final hidden state's maximum absolute error was 9.74 × 10⁻⁶.

The single profiled run took 207.8 seconds for four encrypted block steps. CPU refresh accounted for 93.4 seconds of that evaluator time. Weight preparation, key setup, and the final plaintext checks are outside that timing. The CPU profile identified number-theoretic transforms and RNS decomposition in key switching as substantial costs. These timings describe the tested blocks.

## Fixed prefix with a separate evaluator

A subprocess evaluated two encrypted tokens through the first two trained blocks. It loaded weights-only files and received evaluation keys and encrypted embeddings over a pipe. The client decrypted the two final hidden vectors and checked all 2,048 values. The maximum absolute error was 8.85 × 10⁻⁶. The evaluator also rejected a fixture containing plaintext reference activations when passed as model weights.

## Radeon NTT

The device comparison matched 8,126,464 RNS coefficients against Lattigo across three active modulus levels. The resulting six rotations of encrypted model activations matched the CPU ciphertexts exactly.

The experimental device transform path also ran the encrypted 4,096-wide channel-mix branch. It performed 114 forward polynomial transforms on the Radeon and passed all 2,048 output checks across two inputs. The largest absolute output error was 3.52 × 10⁻⁶.

## First-layer compression

On three held-out plaintext prompts, a rank-256 output basis for the first learned projection preserved all 18 greedy token choices. The Radeon then evaluated the compressed projection on 33 encrypted activations. All 33,792 output slots matched the compressed plaintext reference within 7.3 × 10⁻⁹. The projection used 256 diagonals and 30 rotation keys. The token comparison covers those three prompts.
