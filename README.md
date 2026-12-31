# TrapLab-N2-A733

**A 26.4-billion-parameter model writing 1.556 tokens per second for a full hour on an Orange Pi Zero 3W.** CPU only, 12 GB of RAM, stock clocks, 70.8 °C peak. The C engine is written from scratch for the board's eight Arm cores.

The model is [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) by Fermion Research, a 4.8 GB compressed mixture-of-experts model. You need your own copy. This repository holds the engine, the tools and the raw evidence, and no model data.

![Writing speed by engine stage](docs/img/progression.svg)

| Result | Measured | Build |
| --- | ---: | --- |
| Best full pass, 445 tokens | **1.592 tok/s** | 8-core |
| One hour without stopping | **1.556 tok/s** | 8-core |
| Peak chip temperature in that hour | **70.8 °C** | 8-core |
| Tokens in that hour equal to the reference | **5,062 of 5,062** | 8-core |
| One 1,324-token answer, against our earlier engine | **58% faster, same 1,324 tokens** | 8-core and merged reference |
| Reading a 68-token prompt from a fresh start | **28 s → 16.6 s** | chat, build 9abc1b7c |

Speeds count writing only. Including prompt reading, the hour averaged 1.405 tok/s. "Reference" means [our own earlier engine](#what-equal-means), not Fermion's software.

## Two versions

- **[`engine/`](engine)** is the release to use. It keeps a conversation in memory and uses all eight cores to read messages.
- **[`benchmark/engine-8core/`](benchmark/engine-8core)** is the version that ran for the hour. Kept unchanged so the endurance result can be repeated.

Both write one token at a time with the same method. The chat version has not had its own one-hour run.

## Quick start

On the board, with 64-bit Linux, GCC and Python 3:

```bash
git clone https://github.com/jerem-six/TrapLab-N2-A733 && cd TrapLab-N2-A733
make -C engine                       # needs only GCC with OpenMP
```

Put `neutrino-2-server.weights` and `tokenizer.json` from [Hugging Face](https://huggingface.co/FermionResearch/Neutrino-2) in `model/`. Then create four small helper files from your copy. This step runs on any x86-64 Linux PC or WSL, once:

```bash
pip install fermion-research==0.3.28 torch
python3 tools/prepare_model.py model/neutrino-2-server.weights assets
```

Copy `assets/` to the board, then:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install tokenizers
python3 tools/chat.py                                       # on the board
python3 tools/chat.py --host user@board --dir TrapLab-N2-A733   # or from your PC over SSH
```

The engine takes nearly all of the 12 GB and stops itself at 80 °C. Use a heatsink and a fan: with our first cooling setup an earlier engine hit 95.9 °C in seven minutes. [REPRODUCE.md](REPRODUCE.md) has the full steps and the benchmark commands.

## How it works

![How one token is computed](docs/img/architecture.svg)

- **Weights stay compressed.** Fully unpacked experts would need 24.5 GB. The engine unpacks the busiest ones into a 5.9 GB cache and decodes the rest when needed.
- **Uneven cores get different work.** The two fast cores handle cached experts and attention. The six slow cores decode up to two uncached experts per layer visit at the same time.
- **Attention runs on packed 4- and 5-bit weights.** The input is rotated once instead of unpacking the matrix.
- **The output layer proves its winner.** Most of the 200,058 words get a cheap score with an error limit. Any word that could still win is scored exactly.

Details are in [METHOD.md](docs/METHOD.md). What we tried, including the wrong turns, is in the [engineering notes](docs/ENGINEERING-NOTES.md).

## One hour

![One hour of temperature and speed](docs/img/one-hour.svg)

Ten of the eleven full passes were above 1.5 tok/s. One was 1.399: during it the engine had to reread parts of the model from storage 2,228 times. What pushed them out of memory is unknown.

## What "equal" means

The reference tokens come from the **merged reference engine**, our earlier two-core engine. Its first 17 tokens match our original, unoptimized engine, and its prompt scores differ from that engine by 3.7 × 10⁻⁵ (relative L2).

This is **not** equality with Fermion's official engine. On the same prompt, Fermion's CPU engine picks a different word at the fourth token. Our prompt scores differ from its by 3%. It ran at 0.426 tok/s on this board; it is general-purpose software and was not tuned for the A733. In a small blind test of 15 short questions, each engine got 9 right. That is too few to compare quality.

## Scope and limitations

- One board, one unit. The hour repeats one 445-token text.
- Speed falls as an answer grows: 1.481 tok/s over a single 1,981-token answer.
- The engine always picks the top word. Scores of other words are approximate, so it does not support sampling.
- Not tested: hours of back-to-back chats, long answers to varied prompts, other A733 boards, general model quality.
- No power measurements. The board has no working sensor for it.
- Temperatures depend on cooling: a heatsink and an 80 mm fan at 12 V.

## Check it yourself

`python3 verify.py` recomputes the results table and the other headline numbers from the raw logs in [`evidence/`](evidence), offline and without the model. The published source compiles to the same machine code as the tested builds; see [the build check](docs/BUILD-CHECK.md).

## License and credit

TrapLab's code and documentation are under the [Apache License 2.0](LICENSE). The model is not covered. Neutrino-2 has its own [Fermion Community License](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md), which limits free commercial use. [REDISTRIBUTION.md](REDISTRIBUTION.md) explains what is left out and why.

**Powered by Neutrino, Fermion Research.** Neutrino-2 is built on Inkling-2-Mini by Thinking Machines Lab. The architecture was worked out with the help of [llama.cpp](https://github.com/ggml-org/llama.cpp)'s Inkling-2 support. TrapLab is independent and not affiliated with any of them.

## More from TrapLab

- [TrapLab-A733](https://github.com/jerem-six/TrapLab-A733): YOLOv5s vision benchmarks on the same chip's NPU
- [TrapLab-A733-Vision-LLM](https://github.com/jerem-six/TrapLab-A733-Vision-LLM): 30 FPS vision beside a 4B language model
- [TrapCompute](https://github.com/jerem-six/TrapCompute): four-stream object detection SDK for the A733
