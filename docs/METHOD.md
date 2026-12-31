# Method

## The model's work per token

Neutrino-2 has 24 layers and visits them 48 times per token: layers 0 to 5 once, 6 to 17 three times, 18 to 23 once. Each visit runs attention and picks 8 of 128 experts. That is 384 expert uses per token.

An expert has 7.96 million weights. Unpacked to 8 bits, one token touches 3.06 GB of expert weights and all 3,072 experts would fill 24.5 GB. The board has 12 GB of RAM and measured about 8 GB/s of memory reads. Memory traffic sets the limit more than arithmetic does.

## Reading the packed experts

Expert weights are stored as trellis codes at 4 to 8 bits per group of four weights. Each group is looked up from a 16-bit window sliding along the bit stream:

1. The window goes through a fixed one-to-one shuffle: `x ^= x>>8; x *= 0x88B5; x ^= x>>7; x *= 0xDB2D; x ^= x>>9`, modulo 2¹⁶.
2. Ten bits pick one of 1,024 entries in a small table in the checkpoint, two bits rotate it and four bits set the signs.

Computing the shuffle replaces a 256 KB table with a 16 KB one that fits in the fast core's cache. The engine checks it against all 65,536 states at start-up.

The stored matrices are rotated by a small orthogonal matrix, a Hadamard transform and random signs. Undoing that would expand the weights, so the engine rotates the input instead. All experts of a layer share one rotation, computed once per visit.

## Arithmetic

Inputs become 16-bit integers split into two 8-bit halves. The A76's `SDOT` instruction then multiplies 16 weights at a time. The results differ from the original floating-point engine by 3.7 × 10⁻⁵ to 8.1 × 10⁻⁵ (relative L2 of the prompt scores).

Attention weights use 4 or 5 bits per weight with levels from a normal distribution. They stay packed and are looked up inside the registers. The 4-bit levels are the 16-level Lloyd-Max quantizer; the 5-bit levels are within 0.002 of the 32-level one.

## Expert cache

5.9 GB holds about 740 unpacked experts. Each expert has a score that grows with use and favours recent tokens by a factor of 1.035 per token. A new expert replaces the lowest-scoring one only if its own score is three times higher. In the hour run, most of the 384 uses per token were found in the cache; `evidence/*/engine.log` has the count for every token.

## Sharing work between unequal cores

**Writing.** Uncached experts that will not enter the cache go to the six A55 cores, up to two per visit. Meanwhile the A76 cores compute the others. A second A55 team computes the attention gate matrix while the A76 cores do the rest of attention. The main thread adds the eight results in ascending expert order, so timing cannot change the answer.

Earlier attempts split the same rows across all cores and were slower. Decoding a packed expert is mostly computation on little data. Our explanation is that this suits slow cores when memory is the shared limit; we did not isolate the cause.

**Reading (chat version).** `engine/crew.c` hands out small pieces of each large matrix from one counter. A slow core simply takes fewer. The last ten pieces go to the fast cores so nobody waits for a slow one. Between jobs the helpers wait with the `WFE` instruction, which rests the core. Long messages are read 256 tokens at a time: reading 1,171 tokens at once squeezed memory and left writing at 1.19 tok/s afterwards.

## Output layer

While writing, 98,304 of the 200,058 words first get a cheap 8-bit score with a proven limit on its error. Any word whose upper limit reaches the best exact score is scored again exactly. The winner and its score are therefore exact. Losing words keep approximate scores, which is why the engine offers no sampling.

## How runs were measured

- **Speed:** time between the first and last written token of a pass, taken when each line arrives from the engine. Prompt reading is excluded and reported separately.
- **Heat:** the hottest of five chip sensors, read once a second. The runner also checks every half second and stops at a set limit.
- **Correctness:** every token is compared with the reference as it arrives. A wrong token stops the run.
- **Clocks:** the system defaults. No clock, voltage or governor was changed.
