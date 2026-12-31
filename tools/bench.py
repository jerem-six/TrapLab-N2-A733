#!/usr/bin/env python3
"""Speed, heat and correctness run, on the board. Every token is timed and compared with the reference while it runs.

  python3 tools/bench.py --out runs/quick --tokens 64                      about 1.5 minutes
  python3 tools/bench.py --out runs/pass                                   one full 445-token pass, about 6 minutes
  python3 tools/bench.py --out runs/hour --passes 99 --duration 3600       one hour

Stops at once on a wrong token, a sensor at --stop-temp, low memory, heavy swapping, or Ctrl+C.
Writes config.json, events.jsonl, tokens.csv, telemetry.csv and engine.log to --out. SPDX-License-Identifier: Apache-2.0"""
import argparse, csv, hashlib, json, math, os, re, selectors, signal, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2paths as n2

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", required=True)
ap.add_argument("--engine", default=n2.ENGINE)
ap.add_argument("--prompt", default=n2.ROOT + "/tests/prompt68.ids")
ap.add_argument("--reference", default=n2.ROOT + "/tests/reference.ids", help="expected tokens, or none")
ap.add_argument("--tokens", type=int, default=445, help="tokens per pass")
ap.add_argument("--passes", type=int, default=1)
ap.add_argument("--duration", type=float, default=600, help="seconds; the run ends here even inside a pass")
ap.add_argument("--stop-temp", type=float, default=80)
ap.add_argument("--cache", type=int, default=5900)
ap.add_argument("--logits", action="store_true", help="save the 200,058 prompt scores of each pass")
a = ap.parse_args()

bad = n2.problems(a.engine, n2.WEIGHTS, n2.ASSETS, a.stop_temp)
if bad: sys.exit("not started: " + "; ".join(bad))
out = os.path.abspath(a.out); os.makedirs(out)
os.sched_setaffinity(0, range(6))
ids = open(a.prompt).read().strip(); n = len(ids.split(","))
ref = [] if a.reference == "none" else [int(x) for x in open(a.reference).read().split(",")]
env = n2.engine_env(a.cache)
sha = hashlib.sha256(open(a.engine, "rb").read()).hexdigest()
json.dump({"engine_sha256": sha, "prompt_tokens": n, "tokens_per_pass": a.tokens, "passes": a.passes, "duration": a.duration, "stop_temp": a.stop_temp,
           "env": {k: v for k, v in env.items() if k.startswith(("N2_", "OMP_"))}}, open(out + "/config.json", "w"), indent=1)
paging = lambda: sum(int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin ", "pswpout ")))
halt = []
for s in (signal.SIGINT, signal.SIGTERM): signal.signal(s, lambda *_: halt.append("stopped by the operator"))
tele = subprocess.Popen([sys.executable, HERE + "/telemetry.py", out], start_new_session=True)
ev, tk, raw = open(out + "/events.jsonl", "w"), open(out + "/tokens.csv", "w"), open(out + "/engine.log", "w")
tk.write("segment,index,position,token,logit,mono,wall\n")
t0 = time.monotonic()
def event(kind, **k):
    ev.write(json.dumps({"event": kind, "mono": time.monotonic(), "elapsed": round(time.monotonic() - t0, 3), **k}) + "\n"); ev.flush()
    print(f"[{time.monotonic() - t0:7.1f} s] {kind} " + " ".join(f"{x}={y}" for x, y in k.items()), flush=True)

event("start"); reason, seg, peak = None, 0, 0
low = page = 0; pg, pt = paging(), t0
while not reason:
    cmd = ["taskset", "-c", "6,7", a.engine, n2.WEIGHTS, n2.ASSETS, "--ids", ids, "--ngen", str(a.tokens - 1)]
    if a.logits: cmd += ["--logits", f"{out}/prompt_logits_{seg}.f32"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, start_new_session=True)
    open(out + "/engine.pid", "w").write(str(p.pid)); event("segment_start", segment=seg)
    sel = selectors.DefaultSelector(); buf = {}
    for s in (p.stdout, p.stderr): os.set_blocking(s.fileno(), False); sel.register(s, selectors.EVENT_READ); buf[s] = b""
    seen = chk = 0
    while sel.get_map() and not reason:
        for key, _ in sel.select(0.2):
            s = key.fileobj; d = s.read(); m, w = time.monotonic(), time.time()
            if not d: sel.unregister(s); continue
            *lines, buf[s] = (buf[s] + d).split(b"\n")
            for l in lines:
                l = l.decode(errors="replace"); raw.write(f"{m - t0:.3f} {seg} {l}\n")
                if l.startswith("prompt:"): event("prefill_done", segment=seg, line=l)
                g = re.match(r"token (\d+): id (\d+) logit (\S+)", l)
                if not g: continue
                i, t, v = int(g[1]), int(g[2]), float(g[3]); seen += 1
                tk.write(f"{seg},{i},{n + i},{t},{v},{m:.4f},{w:.4f}\n"); tk.flush()
                if not math.isfinite(v): reason = f"non-finite score at pass {seg} token {i}"
                elif i < len(ref) and t != ref[i]: reason = f"wrong token: pass {seg} token {i} is {t}, reference {ref[i]}"
        now = time.monotonic()
        if now - chk < 0.5: continue
        chk = now; T = n2.temperatures(); hot = max(T, key=T.get); peak = max(peak, T[hot])
        if T[hot] >= a.stop_temp: reason = f"temperature {T[hot]:.1f} C at {hot}"
        low = low + 1 if n2.available_kb() < 300e3 else 0
        if low >= 10: reason = "less than 300 MB available for 5 s"
        if now - pt >= 1:
            q = paging(); page = page + 1 if (q - pg) / (now - pt) > 1280 else 0; pg, pt = q, now
            if page >= 10: reason = "swapping over 5 MB/s for 10 s"
        if halt: reason = halt[0]
        elif now - t0 >= a.duration: reason = reason or "completed"
    if reason: p.terminate()
    try: rc = p.wait(10)
    except subprocess.TimeoutExpired: p.kill(); rc = p.wait()
    open(out + "/engine.pid", "w").write("0")
    if not reason and (rc or seen != a.tokens): reason = f"engine ended early: exit {rc}, {seen} tokens"
    event("segment_end", segment=seg, tokens=seen, exit=rc); seg += 1
    if not reason and (seg >= a.passes or time.monotonic() - t0 >= a.duration): reason = "completed"
event("end", reason=reason)
open(out + "/TELEMETRY_STOP", "w").close()
try: tele.wait(5)
except subprocess.TimeoutExpired: tele.kill()
raw.close(); tk.close()
R = {}
for r in csv.DictReader(open(out + "/tokens.csv")): R.setdefault(int(r["segment"]), []).append((int(r["token"]), float(r["mono"])))
steps, secs = sum(len(s) - 1 for s in R.values()), sum(s[-1][1] - s[0][1] for s in R.values())
checked = sum(min(len(s), len(ref)) for s in R.values()); right = sum(t == ref[i] for s in R.values() for i, (t, _) in enumerate(s) if i < len(ref))
print(f"\n{reason}: {steps / secs if secs else 0:.3f} tok/s while writing, {right} of {checked} checked tokens right, peak {peak:.1f} C")
sys.exit(0 if reason == "completed" else 1)
