#!/usr/bin/env python3
"""Chat with Neutrino-2 on the board.

On the board:         python3 tools/chat.py
From another machine: python3 tools/chat.py --host user@board --dir TrapLab-N2-A733     (needs SSH keys)

Type a message; /new starts a new chat, Ctrl+C stops an answer, /quit leaves. Needs `pip install tokenizers` and
Neutrino-2's tokenizer.json in model/ (or --tokenizer PATH) on the machine this runs on. SPDX-License-Identifier: Apache-2.0"""
import argparse, os, re, shlex, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2paths as n2

OPENING = ("<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>"
           "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>")
ASK = "<|message_user|><|content_text|>", "<|end_message|><|message_model|><|content_text|>"
END, CLOSE = 200006, 200010             # end of turn, end of message


class Board:
    """One running engine. say() yields tokens; read_s, answer and why describe the last answer."""
    def __init__(s, host, folder, tokenizer, context=2048, opening=None):
        if tokenizer:
            from tokenizers import Tokenizer
            s.tok = Tokenizer.from_file(tokenizer)
        s.closing, s.answer = [], []
        ids = ",".join(map(str, opening or s.enc(OPENING)))
        if host:
            # The folder is relative to the remote home directory unless it starts with a slash.
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=20", host,
                   f"python3 {shlex.quote(folder + '/tools/serve.py')} --context {context} --ids {ids}"]
        else:
            cmd = [sys.executable, HERE + "/serve.py", "--context", str(context), "--ids", ids]
        # Its own process group, so Ctrl+C reaches only this program.
        own = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        s.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, **own)
        s.wait("ready")

    def enc(s, t): return s.tok.encode(t, add_special_tokens=False).ids
    def plain(s, t): return s.enc(t.replace("<|", "< |"))        # typed text cannot forge control tokens
    def send(s, t): s.p.stdin.write(t + "\n"); s.p.stdin.flush()

    def line(s):
        l = s.p.stdout.readline()
        if not l: raise SystemExit("the engine has closed")
        if l.startswith("error"): raise RuntimeError(l[6:].strip())
        return l.rstrip()

    def wait(s, w):
        while not (l := s.line()).startswith(w): pass
        return l

    def new(s): s.send("new"); s.wait("ready"); s.closing = []
    def ask_ids(s, text): return s.closing + s.enc(ASK[0]) + s.plain(text) + s.enc(ASK[1])

    def say(s, text, most=1500): return s.say_ids(s.ask_ids(text), most)

    def say_ids(s, ids, most):
        s.sent = ids
        t = time.time()
        s.send(f"say {most} " + ",".join(map(str, s.sent)))
        s.answer, s.logit = [], []
        s.read_s = float(s.wait("read").split()[-2])
        s.first_s = None
        while True:
            l = s.line()
            if g := re.match(r"token \d+: id (\d+) logit (\S+)", l):
                s.first_s = s.first_s or time.time() - t
                s.answer.append(int(g[1])); s.logit.append(g[2])
                yield int(g[1])
            elif l.startswith("done"): break
        s.why = l.split()[1]
        s.write_s = float(re.search(r"in ([\d.]+) s", l)[1])
        s.context = l.split("context ")[1]
        s.closing = s.after(s.answer[-1])

    @staticmethod
    def after(last): return [] if last == END else [END] if last == CLOSE else [CLOSE, END]

    def interrupt(s):
        s.send("stop")
        last = s.answer[-1] if s.answer else 0
        while not (l := s.line()).startswith("done"):
            if l.startswith("token"): last = int(l.split()[3])
        s.closing = s.after(last)

    def close(s):
        s.send("quit"); s.p.stdin.close()
        return s.p.stdout.read().strip().splitlines()[-1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", help="user@board; leave out when running on the board")
    ap.add_argument("--dir", default="TrapLab-N2-A733", help="repository folder on the board")
    ap.add_argument("--tokenizer", default=n2.TOKENIZER)
    ap.add_argument("--context", type=int, default=2048)
    a = ap.parse_args()
    if not os.path.exists(a.tokenizer): sys.exit(f"tokenizer not found: {a.tokenizer}")
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    print("TrapLab-N2-A733. Powered by Neutrino, Fermion Research.\nStarting the engine, about 15 seconds...")
    try: b = Board(a.host, a.dir, a.tokenizer, a.context)
    except RuntimeError as e: sys.exit(f"the engine did not start: {e}")
    print("Ready. /new starts a new chat, Ctrl+C stops an answer, /quit leaves.")
    while True:
        try: text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt): break
        if text == "/quit": break
        if text == "/new": b.new(); print("New chat."); continue
        if not text: continue
        got, shown = [], ""
        try:
            for t in b.say(text):
                got.append(t)
                full = b.tok.decode(got, skip_special_tokens=True)
                if not full.endswith("\ufffd"): print(full[len(shown):], end="", flush=True); shown = full
        except KeyboardInterrupt:
            print("\n(stopping)"); b.interrupt(); continue
        except RuntimeError as e: print(f"({e}; /new starts a new chat)"); continue
        print(f"\n  [waited {b.first_s:.1f} s, {len(b.answer)} tokens at {(len(b.answer) - 1) / max(b.write_s, .01):.2f} tok/s, context {b.context}]")
    print(*b.close())


if __name__ == "__main__": main()
