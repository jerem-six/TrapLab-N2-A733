"""Shared defaults. SPDX-License-Identifier: Apache-2.0
model/neutrino-2-server.weights, model/tokenizer.json and assets/ live in the repository folder unless told otherwise."""
import glob, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = ROOT + "/engine/build/n2run"
WEIGHTS = os.environ.get("N2_WEIGHTS", ROOT + "/model/neutrino-2-server.weights")
ASSETS = os.environ.get("N2_ASSETS", ROOT + "/assets")
TOKENIZER = os.environ.get("N2_TOKENIZER", ROOT + "/model/tokenizer.json")
WEIGHTS_BYTES = 4795427584


def engine_env(cache_mb=5900):
    """The settings every published measurement used."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("N2_", "OMP_", "GOMP_"))}
    if "N2_CREW" in os.environ:
        env["N2_CREW"] = os.environ["N2_CREW"]
    env.update(N2_POLICY="1", N2_CACHE_MB=str(cache_mb), N2_HEAD="1", N2_ATTN="2", N2_PREFAULT="0",
               OMP_NUM_THREADS="2", OMP_PROC_BIND="true")
    return env


def temperatures():
    return {open(z + "/type").read().strip(): int(open(z + "/temp").read()) / 1000
            for z in glob.glob("/sys/class/thermal/thermal_zone*")}


def available_kb():
    return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))


def running():
    """True if an engine is already running: two at once do not fit in 12 GB."""
    for p in glob.glob("/proc/[0-9]*/comm"):
        try:
            if open(p).read().strip() == "n2run":
                return True
        except OSError:
            pass
    return False


def problems(engine, weights, assets, limit):
    out = []
    if not os.access(engine, os.X_OK): out.append(f"engine not built: {engine}")
    if not os.path.exists(weights): out.append(f"checkpoint not found: {weights}")
    elif os.path.getsize(weights) != WEIGHTS_BYTES: out.append("checkpoint has the wrong size")
    for f in ("manifest.txt", "mix16.bin", "rotations.bin", "attn_rotations.bin"):
        if not os.path.exists(f"{assets}/{f}"): out.append(f"missing {assets}/{f}; run tools/prepare_model.py")
    if running(): out.append("an engine is already running")
    if available_kb() < 9.8e6: out.append("less than 9.8 GB of memory available")
    if max(temperatures().values()) >= limit: out.append("already at the temperature limit")
    return out
