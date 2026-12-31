#!/usr/bin/env python3
"""Chat correctness, on the board, about 2.5 minutes. A running conversation must give the same words and printed scores as a
fresh start that reads the whole conversation at once. SPDX-License-Identifier: Apache-2.0
  python3 tests/test_chat.py [--long]      --long adds 30 tokens after a 300-token text, checked against tests/reference.ids"""
import json, os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/tools")
import n2paths as n2
from chat import Board

os.sched_setaffinity(0, range(6))
ids = lambda f: [int(x) for x in open(f"{ROOT}/tests/{f}").read().split(",")]
Q = json.load(open(ROOT + "/tests/questions.json"))
opening = Q["opening"]
history, cases, ok = ids("prompt68.ids")[:opening], [], True
b = Board(None, None, None, 1024, history)
for q in Q["questions"]:
    list(b.say_ids(b.closing + q["ids"], 40))
    history += b.sent
    cases.append((list(history), list(zip(map(str, b.answer), b.logit)), b.first_s, (len(b.answer) - 1) / b.write_s))
    history += b.answer
if "--long" in sys.argv:
    b.new()
    text = ids("prompt68.ids") + ids("reference.ids")
    b.send("say 30 " + ",".join(map(str, text[opening:300]))); b.wait("read")
    got = []
    while not (l := b.line()).startswith("done"):
        if l.startswith("token"): got.append(int(l.split()[3]))
    same = got == text[300:330]; ok &= same
    print("30 tokens after a 300-token text equal the reference:", same)
print(*b.close())
for i, (prompt, chat, wait, speed) in enumerate(cases, 1):
    o = subprocess.run(["taskset", "-c", "6,7", n2.ENGINE, n2.WEIGHTS, n2.ASSETS, "--ids", ",".join(map(str, prompt)), "--ngen", str(len(chat) - 1)],
                       env=n2.engine_env(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
    same = re.findall(r"^token \d+: id (\d+) logit (\S+)", o, re.M) == chat; ok &= same
    print(f"turn {i}: waited {wait:.1f} s, {len(chat)} tokens at {speed:.2f} tok/s; words and scores equal a fresh start: {same}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
