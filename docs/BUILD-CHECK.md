# Build check of this release

Done on 30 December 2026 (31 December UTC) on the board used for all measurements. It shows that the published source behaves like the tested engines. It is not a new benchmark.

**What changed for publication:** comments, license headers, and the build file. The default build leaves out the experimental GPU and NPU code, so it needs no vendor libraries. The computing code was not touched.

| Check | Result |
| --- | --- |
| Clean build of both engines from this folder, GCC 14.2.0 | done, default build without warnings |
| Machine code of every source file against the tested builds | identical: 12 of 12 files (chat), 11 of 11 (8-core) |
| Constant tables | identical in the 10 and 9 files of the default build |
| Helper files made by `tools/prepare_model.py` | all four identical to those used in testing |
| Chat release: 68-token prompt, 64 tokens | 64 of 64 right, 1.566 tok/s, 63.6 °C |
| 8-core engine: same test | 64 of 64 right, 1.581 tok/s, 65.0 °C |
| All 200,058 prompt scores, both engines | bit-identical to the one-hour run |
| `tests/test_chat.py --long` | passed: 36 chat tokens and scores equal fresh starts, 30 tokens after a 300-token text equal the reference, 75.4 °C |
| `tools/chat.py` from a PC over SSH | two short chats answered |

The program files differ from the tested ones because the GPU and NPU code is linked out:

| Build | Tested | This release |
| --- | --- | --- |
| Chat | `2cc15e50de28` | `a75148c7719b` |
| 8-core | `295bfab9a793` | `6c7ab6eec1ff` |

Logs are in [`evidence/release-build-check`](../evidence/release-build-check).
