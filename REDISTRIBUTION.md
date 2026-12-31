# What is included, what is not, and why

## Included, under Apache 2.0

TrapLab's own engine source, tools, tests, documentation, charts, timing logs and temperature logs. The logs contain token numbers and winning scores of text the model wrote. Fermion's license says text produced by the model belongs to the user, and allows publishing benchmark results.

## Not included

| Material | Why | How you get it |
| --- | --- | --- |
| Neutrino-2 weights, tokenizer | Fermion Community License 1.1: may be shared only under that license | [Hugging Face](https://huggingface.co/FermionResearch/Neutrino-2) |
| Four helper files (`assets/`) | Tensor directory and rotations derived from the model | `tools/prepare_model.py` makes them from your copy |
| Test fixtures and full score arrays | Decoded weights and model output | Only their hashes are published |
| `fermion-research` package | Not needed at run time. `prepare_model.py` calls it once | `pip install fermion-research==0.3.28` |
| Vendor GPU and NPU libraries | Proprietary, unused by default | Board vendor |
| Compiled binaries | Not needed | `make` |

## Where the code came from

- **Engine:** written by TrapLab. It contains no source code from Fermion, llama.cpp or Thinking Machines Lab.
- **Architecture:** worked out from llama.cpp's Inkling-2 implementation (MIT, commit `cbe12fce`), Inkling-2-Mini's published configuration (Apache 2.0), and by comparing results with Fermion's published package.
- **Weight format:** the container's directory is readable JSON. The packing was worked out by running functions of Fermion's published Python package on chosen inputs and comparing outputs. The package's notice puts it under Apache 2.0.
- **Constants:** two multipliers in the trellis state order (`0x88B5`, `0xDB2D`) are part of the weight format, needed to read it. The 3- and 4-bit attention levels are textbook Lloyd-Max levels of a normal distribution. The 5-bit levels are close to the same series and were read from the package.

## Model terms to know

- Free for personal, research and educational use, and for organisations under US$1M in both revenue and funding. Commercial use must be registered.
- Outputs may not be used to train other language models.
- Products must show "Powered by Neutrino, Fermion Research". `tools/chat.py` does. Keep it if you build on this.
- "Neutrino" is Fermion's trademark. This project uses the name to say which model it runs.

This is a plain-language summary, not legal advice. The [license](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) decides.
