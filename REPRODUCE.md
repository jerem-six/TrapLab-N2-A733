# Reproduce

## What you need

| | Used here |
| --- | --- |
| Board | Orange Pi Zero 3W, Allwinner A733, 12 GB: two Cortex-A76 at 2002 MHz (cores 6 and 7), six Cortex-A55 (cores 0 to 5) |
| System | Orange Pi 1.0.2 Trixie (Debian 13), Linux 6.6.98-sun60iw2, GCC 14.2.0, default clocks |
| Cooling | heatsink and 80 mm fan at 12 V |
| Model | `neutrino-2-server.weights`, 4,795,427,584 bytes, SHA-256 `6829da98…deac7be` |
| PC, once | Linux x86-64 or WSL, Python 3.12, `fermion-research==0.3.28`, `torch` |

The code assumes this core layout. Other boards need changes to the core numbers in `engine/crew.c`, `engine/expert.c`, `engine/attn_weights.c` and the tools.

## 1. Build

```bash
make -C engine
make -C benchmark/engine-8core
```

`make cross` builds on another Linux machine with `aarch64-linux-gnu-gcc`. `make ACCEL=1` adds the experimental GPU and NPU paths, which need OpenCL and the vendor's VIPLite SDK. They were slower or unfinished and played no part in any result.

## 2. Model files

Read and accept the [model license](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) first. Put `neutrino-2-server.weights` and `tokenizer.json` in `model/`, or point `N2_WEIGHTS` and `N2_TOKENIZER` at them.

```bash
python3 tools/prepare_model.py model/neutrino-2-server.weights assets
```

It checks the checkpoint, writes four files (456 KB) and compares each with the SHA-256 of the files used in testing. They are derived from the model, so keep them private.

## 3. Test

```bash
python3 tools/bench.py --out runs/quick --tokens 64     # about 1 minute
python3 tests/test_chat.py --long                       # about 5 minutes
```

The first compares 64 tokens with the reference. The second checks that a running chat gives the same words and scores as fresh starts.

## 4. Measure

```bash
B=benchmark/engine-8core/build/n2run
python3 tools/bench.py --engine $B --out runs/pass                                    # 1.592 tok/s
python3 tools/bench.py --engine $B --out runs/hour --passes 99 --duration 3600        # 1.556 tok/s, 70.8 °C
python3 tools/bench.py --engine $B --out runs/long --tokens 1324 --duration 1200      # 1.507 tok/s
```

Run one engine at a time and close other programs. The first start after a reboot reads the checkpoint from storage and is slower.

`tools/bench.py` is a cleaned-up version of the runner behind the published logs. The new version was tested only with the 64-token run in [BUILD-CHECK.md](docs/BUILD-CHECK.md).

## 5. Check the published numbers

```bash
python3 verify.py             # Python 3.9+, any computer
python3 docs/make_charts.py   # redraws the charts from the logs
```

## Settings

`tools/n2paths.py` sets these for every run: `N2_POLICY=1 N2_CACHE_MB=5900 N2_HEAD=1 N2_ATTN=2 N2_PREFAULT=0 OMP_NUM_THREADS=2 OMP_PROC_BIND=true`, started with `taskset -c 6,7`. `N2_CREW=0` turns off eight-core reading in the chat version.
