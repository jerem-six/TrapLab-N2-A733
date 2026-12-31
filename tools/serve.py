#!/usr/bin/env python3
"""Board side of the chat: keeps one engine running, relays its input and output, and stops it at the temperature limit.
SPDX-License-Identifier: Apache-2.0"""
import argparse, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n2paths as n2

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--ids", required=True, help="opening tokens, comma separated")
ap.add_argument("--context", type=int, default=2048)
ap.add_argument("--cache", type=int, default=5900, help="expert cache in MB")
ap.add_argument("--stop-temp", type=float, default=80)
ap.add_argument("--engine", default=n2.ENGINE)
a = ap.parse_args()
bad = n2.problems(a.engine, n2.WEIGHTS, n2.ASSETS, a.stop_temp)
if bad:
    print("error " + "; ".join(bad), flush=True)
    sys.exit(2)
os.sched_setaffinity(0, range(6))
# The engine shares this program's input and output, so a lost connection ends it.
p = subprocess.Popen(["taskset", "-c", "6,7", a.engine, n2.WEIGHTS, n2.ASSETS, "--ids", a.ids, "--serve", str(a.context)],
                     env=n2.engine_env(a.cache), stderr=open(n2.ROOT + "/last_run.log", "w"))
peak = 0
try:
    while p.poll() is None:
        hot = max(n2.temperatures().values())
        peak = max(peak, hot)
        if hot >= a.stop_temp:
            p.kill()
            print(f"error stopped at {hot:.1f} C", flush=True)
        time.sleep(0.5)
except KeyboardInterrupt:
    p.terminate()
    p.wait()
print(f"closed exit {p.returncode}, peak {peak:.1f} C", flush=True)
