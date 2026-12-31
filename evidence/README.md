# Evidence

Raw logs from the board. Home paths, addresses, account names and lab folder names were replaced; measurements were not edited. `python3 ../verify.py` recomputes the published numbers from these files.

| Folder | What ran | Engine SHA-256 |
| --- | --- | --- |
| `8core-one-hour` | 445-token text repeated for 60 minutes | `295bfab9a793` |
| `8core-full-pass` | one 445-token pass, best result | `295bfab9a793` |
| `8core-long-answer` | one unbroken 1,981-token answer. The first 1,324 are checked; the rest continue past the model's end marker | `295bfab9a793` |
| `merged-reference-long-answer` | the same answer by the merged reference engine, same day and cooling | `352114a344c7` |
| `merged-reference-heat-stop` | merged reference engine, planned 30 minutes, stopped at 441 s by heat, first cooling | `352114a344c7` |
| `fixed-engine-thirty-minutes` | corrected follow-up engine, new cooling | `5831093b98a3` |
| `split-engine-full-pass` | first engine with work split over eight cores | `82d55972b16d` |
| `fermion-official-cpu-engine` | Fermion's `fermion-research` 0.3.45 CPU engine, same prompt | driver script |
| `chat8` | chat release `2cc15e50de28`; fresh-start time from build `9abc1b7c` | |
| `original-engine` | first correct engine. The 0.157 tok/s run used its `--keep` mode, which holds attention weights in RAM | |
| `merged-reference-prompt35` | merged reference engine, 35-token prompt, 17 of 17 tokens | `352114a344c7` |
| `blind-test` | 15 short questions scored before unmasking. Key: `auto` is Fermion's engine, `tuned` is our 8-core engine, `bf16` is Fermion's in a more precise mode. Question 16 did not finish | |
| `release-build-check` | short check of the published source, see [BUILD-CHECK](../docs/BUILD-CHECK.md) | |
| `cpu-gpu-npu-test` | four tokens with CPU, GPU and NPU together, and the same program on the CPU alone | `5659f11d4565` |

Each run has `tokens.csv` (every token, its score, its time), `telemetry.csv` (one row a second), `events.jsonl`, `config.json` and `engine.log`. In `report.json`, "original" in the token check means the merged reference engine's tokens; for the prompt scores it means the original engine.

Earlier experiments that did not reach the released engine are summarised in the [engineering notes](../docs/ENGINEERING-NOTES.md).
