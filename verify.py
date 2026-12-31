#!/usr/bin/env python3
"""Recompute every headline number from the raw logs in evidence/. Offline, no board, no model, Python 3.9+ standard library.
SPDX-License-Identifier: Apache-2.0

  python3 verify.py            check the file hashes and all claims
  python3 verify.py --update   maintainers: rewrite SHA256SUMS"""
import csv, hashlib, json, os, re, statistics, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); E = ROOT + "/evidence/"
SKIP = {".git", "build", "bacc", "assets", "model", "runs", "__pycache__", ".venv"}
fails = 0


def files():
    for d, sub, names in os.walk(ROOT):
        sub[:] = sorted(x for x in sub if x not in SKIP)
        for n in sorted(names):
            r = os.path.relpath(os.path.join(d, n), ROOT).replace(os.sep, "/")
            if r not in ("SHA256SUMS", "last_run.log"): yield r


def sha(p): return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


def check(what, got, want, tol=0):
    global fails
    ok = abs(got - want) <= tol if tol else got == want
    fails += not ok
    show = f"{got:.4f}" if isinstance(got, float) else got
    print(f"{'ok  ' if ok else 'FAIL'} {what}: {show}" + ("" if ok else f" (expected {want})"))


class Run:
    def __init__(s, name):
        s.passes = {}
        for r in csv.DictReader(open(E + name + "/tokens.csv")):
            s.passes.setdefault(int(r["segment"]), []).append((int(r["token"]), r["logit"], float(r["mono"])))
        s.engine = json.load(open(E + name + "/config.json"))["engine_sha256"][:12]
        ev = [json.loads(l) for l in open(E + name + "/events.jsonl")]
        s.end = next(e for e in ev if e["event"] == "end")
        s.start = next(e["mono"] for e in ev if e["event"] == "start")
        # hottest of all five sensors, one sample a second, while the run lasted
        s.temps = [max(float(v) for k, v in r.items() if k.startswith("T_")) for r in csv.DictReader(open(E + name + "/telemetry.csv"))
                   if s.start <= float(r["mono"]) <= s.end["mono"]]
        s.prompts = [float(x) for x in re.findall(r"prompt: \d+ tokens in ([\d.]+) s", open(E + name + "/engine.log").read())]
    def all(s): return [t for p in s.passes.values() for t in p]
    def speed(s, first=None):
        """tokens per second between the first and last token of each pass; prompt reading excluded"""
        P = [p[:first] for p in s.passes.values()]
        return sum(len(p) - 1 for p in P) / sum(p[-1][2] - p[0][2] for p in P)
    def right(s, ref): return sum(t[0] == ref[i] for p in s.passes.values() for i, t in enumerate(p) if i < len(ref))


def claims():
    merged = Run("merged-reference-long-answer"); ref = [t[0] for t in merged.all()]
    check("tests/reference.ids equals the merged reference engine's long answer", [int(x) for x in open(ROOT + "/tests/reference.ids").read().split(",")] == ref, True)
    heat = Run("merged-reference-heat-stop")
    check("  and its earlier 445 tokens, from the heat-stopped run", [t[0] for t in heat.all()] == ref[:445], True)
    o = [int(x) for x in re.findall(r"^token \d+: id (\d+)", open(E + "original-engine/prompt68-17-tokens.log").read(), re.M)]
    check("  and the original unoptimized engine, tokens compared", (len(o), o == ref[:17]), (17, True))

    print("\nFull pass, 8-core engine")
    r = Run("8core-full-pass"); check("engine", r.engine, "295bfab9a793")
    check("tok/s while writing", r.speed(), 1.592, .0005); check("tokens equal to the merged reference engine", r.right(ref), 445); check("peak C", max(r.temps), 65.9, .05)

    print("\nOne hour, 8-core engine")
    r = Run("8core-one-hour"); n = len(r.all()); check("engine", r.engine, "295bfab9a793")
    check("minutes", (r.end["mono"] - r.start) / 60, 60.0, .1); check("ended", r.end["reason"], "completed")
    check("tok/s while writing", r.speed(), 1.556, .0005); check("tok/s including prompt reading", n / (r.end["mono"] - r.start), 1.405, .0005)
    check("tokens written", n, 5062); check("tokens equal to the merged reference engine", r.right(ref), 5062)
    full = [(len(p) - 1) / (p[-1][2] - p[0][2]) for p in r.passes.values() if len(p) == 445]
    check("full passes, of which above 1.5 tok/s", (len(full), sum(x > 1.5 for x in full)), (11, 10)); check("slowest full pass", min(full), 1.399, .0005)
    check("peak C", max(r.temps), 70.8, .05); check("mean of the hottest sensor C", statistics.mean(r.temps), 64.7, .1)
    check("prompt reading, median s", statistics.median(r.prompts), 27.9, .06)
    h = json.load(open(E + "prompt-score-hashes.json"))["runs"]["8core-one-hour"]
    check("prompt scores: passes, distinct results", (len(h), len(set(h.values()))), (12, 1))

    print("\nOne long answer, same prompt and cooling, two engines")
    r = Run("8core-long-answer"); check("engine", r.engine, "295bfab9a793"); check("the merged reference engine engine", merged.engine, "352114a344c7")
    check("tokens and printed scores equal", sum(a[:2] == b[:2] for a, b in zip(r.all(), merged.all())), 1324); check("  of", len(ref), 1324)
    a, b = r.speed(1324), merged.speed(1324)
    check("8-core tok/s", a, 1.507, .0005); check("the merged reference engine tok/s", b, .954, .0005); check("faster by %", 100 * (a / b - 1), 57.9, .1)
    check("8-core tok/s over all 1,981 tokens", r.speed(), 1.481, .0005); check("peak C", max(r.temps), 69.1, .05); check("the merged reference engine peak C", max(merged.temps), 65.2, .05)

    print("\nChat release")
    chat = json.load(open(E + "chat8/final-build.json")); same = total = 0
    for i, c in enumerate(chat[:4], 1):
        cold = re.findall(r"^token \d+: id (\d+) logit (\S+)", open(E + f"chat8/cold-{i}.log").read(), re.M)
        got = list(zip(map(str, c["answer"]), c["logit"])); total += len(got); same += sum(x == y for x, y in zip(got, cold))
    check("tokens and printed scores equal to fresh starts of the 8-core engine", (same, total), (126, 126))
    check("waits s, four messages", [round(c["wait"], 1) for c in chat[:4]], [5.3, 6.0, 4.3, 8.9])
    check("  with two-core reading", [round(c["wait"], 1) for c in json.load(open(E + "chat8/two-core-session.json"))[:4]], [7.0, 8.6, 6.2, 13.6])
    check("68-token fresh start s (build 9abc1b7c)", float(re.search(r"prompt: 68 tokens in ([\d.]+)", open(E + "chat8/cold-start-build-9abc1b7c.log").read())[1]), 16.59)

    print("\nEarlier stages")
    log = open(E + "original-engine/first-board-run.log").read(); check("original engine, 35-token prompt s", float(re.search(r"prompt: 35 tokens in ([\d.]+)", log)[1]), 88.87)
    steps = [float(v) for v in re.findall(r"^step \d+: ([\d.]+) s", open(E + "original-engine/prompt68-17-tokens.log").read(), re.M)]
    check("original engine, attention weights kept in RAM: tok/s", len(steps) / sum(steps), .157, .0005)
    check("merged reference engine, first cooling: tok/s", heat.speed(), 1.104, .0005); check("  stopped by", heat.end["reason"].split(",")[0], "temperature 95.9 C at cpul_thermal_zone")
    check("  after s", heat.end["elapsed"], 441.3, .1)
    r = Run("fixed-engine-thirty-minutes"); check("30 minutes, new cooling: tok/s", r.speed(), 1.351, .0005); check("  peak C", max(r.temps), 73.6, .05); check("  tokens equal", r.right(ref), 2225)
    r = Run("split-engine-full-pass"); check("first eight-core split: tok/s", r.speed(), 1.522, .0005); check("  tokens equal", r.right(ref), 445)
    r = Run("fermion-official-cpu-engine"); check("Fermion's own CPU engine on this board: tok/s", r.speed(), .426, .0005)
    p = [t[0] for t in r.all()]; check("  tokens at the same position as ours", sum(x == y for x, y in zip(p, ref)), 17); check("  first different token (counting from 1)", next(i for i, (x, y) in enumerate(zip(p, ref), 1) if x != y), 4)
    s = json.load(open(E + "blind-test/scores.json")); check("blind test: official and ours right, of", (sum(x["A"]["exact"] for x in s), sum(x["B"]["exact"] for x in s), len(s)), (9, 9, 15))


def accelerators():
    print("\nCPU, GPU and NPU together (four tokens)")
    out = {}
    for n in ("cpu-only", "cpu-gpu-npu"):
        t = open(E + "cpu-gpu-npu-test/%s.log" % n).read(); s = [float(v) for v in re.findall(r"^step \d+: ([\d.]+) s", t, re.M)]
        out[n] = sum(s) / len(s), re.findall(r"^token \d+: (.*)", t, re.M), [float(v) for v in re.findall(r"^NPU head run \d+: 9728 rows, ([\d.]+) ms", t, re.M)]
    check("CPU alone, s per token", out["cpu-only"][0], 1.22, .005); check("all three, s per token", out["cpu-gpu-npu"][0], 2.07, .005)
    check("same tokens and scores", out["cpu-only"][1] == out["cpu-gpu-npu"][1], True); n = out["cpu-gpu-npu"][2]; check("NPU runs", len(n), 4); check("NPU ms per run", sum(n) / 4, 3.62, .005)


def release():
    print("\nThis release's own builds (short check)")
    ref = [int(x) for x in open(ROOT + "/tests/reference.ids").read().split(",")]
    for name, sha12 in (("chat-release", "a75148c7719b"), ("8core", "6c7ab6eec1ff")):
        r = Run("release-build-check/" + name); check(name + " engine", r.engine, sha12); check("  tokens equal to the merged reference engine", r.right(ref), 64)


def main():
    global fails
    if "--update" in sys.argv:
        open(ROOT + "/SHA256SUMS", "w", newline="\n").write("".join(f"{sha(p)}  {p}\n" for p in files())); print("SHA256SUMS written"); return
    want = dict(reversed(l.split("  ", 1)) for l in open(ROOT + "/SHA256SUMS").read().splitlines()); have = {p: sha(p) for p in files() if p in want}
    bad = [p for p in want if have.get(p) != want[p]]; fails += len(bad)
    print(f"{len(want) - len(bad)} of {len(want)} files match SHA256SUMS" + "".join("\nFAIL " + p for p in bad) + "\n")
    claims(); accelerators(); release(); print("\nALL CHECKS PASS" if not fails else f"\n{fails} CHECKS FAILED"); sys.exit(bool(fails))


if __name__ == "__main__": main()
