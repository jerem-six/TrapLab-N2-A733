# Engineering notes: what we tried

What worked, what failed and what we got wrong on the way to the released engine. Numbers marked † come from lab notes; their raw logs are not published here. All others can be recomputed with `verify.py`. Most † results are single runs, so treat small differences as noise.

## Decoding and caching

| Idea | Result |
| --- | --- |
| Compute the 65,536-entry shuffle with a formula | Kept. A 256 KB table became a 16 KB one. Checked against every entry at start-up |
| Keep busy experts unpacked as 8-bit integers | Kept. A cached use costs about 0.9 ms against 2.5 to 2.9 ms for an uncached one † |
| Rotate shared inputs once per visit and reuse decoded output rows | Kept |
| Store cached experts at half the size | Exact, but slower: 1.78 against 0.72 ns per group of weights †. More cache hits did not mean more speed |
| Smarter cache replacement | Misses per step fell from 133 to 91, but the time per step hardly moved: 0.920 to 0.913 s † |
| Larger cache | 6.0 GB helped in one run. 6.5 GB was 7% slower than 5.0 GB, because packed model pages were pushed out of memory † |
| Decode and multiply in one step on the fast cores | Exact, slower † |

Together, the kept changes became the merged reference engine: 16.56 s for the 35-token prompt and 0.816 s per written token over 16 steps †, against 88.87 s for that prompt on the original engine.

## Heat and slowdown

The merged reference engine stopped at 95.9 °C after 441 seconds. Its speed had already fallen 14% †.

- The fast cores ran at full clock 98.6% of the time and logged no throttling. The slow cores were limited for 113.5 s †.
- Attention time grew from 0.193 to 0.359 s per token as the text got longer †. Other parts did not grow.
- The cause was memory layout: the engine jumped 4,096 bytes for each past token. Storing each head's data together cut attention over 480 tokens from about 165 to about 50 ms in a separate test †.

## Graphics and neural processors

| Test | Result |
| --- | --- |
| First GPU decoder | Over 99.9% of words wrong †. The driver handled an OpenCL byte swap incorrectly |
| Corrected GPU decoder, alone | 0 wrong words of 5,308,416 at each rate. 21% more decoding speed beside the CPU † |
| The same decoder inside the engine | Correct, but slower. Loading uncached experts took 1.3 to 1.7 s per token against 0.56 to 0.73 s †. The engine sends small jobs and waits for each |
| GPU for cached experts | Exact, slower than one fast core † |
| NPU for 9,728 of 200,058 output rows | Ran in 3.6 ms per token with about 1% error. The CPU still scored every row, so it saved nothing |
| CPU, GPU and NPU together | 2.07 s per token against 1.22 s on the CPU alone, with the same four tokens |

## Reaching for 1.5 tokens per second

We measured memory reads levelling off near 8 GB/s: 6.6 with one fast core, 7.8 with two, 8.0 with all eight †. One token uses 3.06 GB of expert weights. From this we concluded that rearranging work or adding cores could not reach the target. A second estimate put the practical ceiling at 1.44.

**Both were wrong.** They assumed all cores share the same kind of work. The estimates themselves were built from real measurements.

| Idea | Result |
| --- | --- |
| Slow cores share cached experts | Exact, about 5% slower † |
| Slow cores share decoding, split by rows | They did 48% of the rows and saved no time: 6.94 against 6.86 s † |
| Guess and pre-decode the next experts | 72% guessed right, but slower and hotter † |
| Draft several tokens and check them in one pass | Works when the drafts are right. No good source: repeated text gave 1.07 to 1.14 tokens per pass, early layers got 3 of 13 right † |
| Use half the experts | 1.397 tok/s, 0 of 10 tokens right. Rejected † |
| Skip low-weight experts | 1.520 tok/s, but 116 of 121 top words matched. Rejected † |
| Give each uncached expert, whole, to the slow cores | **1.522 tok/s over 445 tokens, every token equal** |
| Up to two experts, plus the attention gate matrix | **1.592 tok/s over 445 tokens, every token equal** |

For the first eight-core version, each expert computed on the slow cores was also recomputed on the fast ones in a separate run: 1,045 of 1,045 results were byte-identical †.

## Two mistakes worth knowing about

- **A test that could not fail.** Quick checks used a one-token prompt. Some follow-up engines added partial sums in a different order and wrote wrong tokens on longer prompts, which that test could not show. Checks now use 35- and 68-token prompts.
- **Helper threads on the wrong core.** The first eight-core prompt reading took 52 s instead of 28 †. An OpenMP region inside a helper thread moved the helpers onto a fast core. Removing it, and using smaller pieces of work, brought a 68-token prompt to 16.6 s.
