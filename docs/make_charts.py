#!/usr/bin/env python3
"""Draw docs/img/*.svg from evidence/. Standard library only. SPDX-License-Identifier: Apache-2.0"""
import csv, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.dont_write_bytecode = True
from verify import Run, E
BLUE, ORANGE, INK, SOFT, GRID, BG = "#257de0", "#f47230", "#1d1f23", "#5d6470", "#e3e6ea", "#ffffff"


class Svg:
    def __init__(s, w, h, title, sub):
        s.w, s.h = w, h
        s.o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-label="{title}">',
               f'<rect width="{w}" height="{h}" rx="10" fill="{BG}"/>']
        s.text(28, 38, title, 20, INK, weight=600); s.text(28, 60, sub, 13.5, SOFT)
    def text(s, x, y, t, size=13, fill=SOFT, anchor="start", weight=400):
        t = str(t).replace("&", "&amp;").replace("<", "&lt;")
        s.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>')
    def line(s, x1, y1, x2, y2, c=GRID, w=1, dash=""): s.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def path(s, pts, c, w=2): s.o.append(f'<polyline fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
    def bar(s, x, y, w, h, c): s.o.append(f'<path d="M{x},{y}h{max(w - 4, 0):.1f}q4,0 4,4v{h - 8}q0,4 -4,4h-{max(w - 4, 0):.1f}z" fill="{c}"/>')
    def box(s, x, y, w, h, fill, stroke): s.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
    def arrow(s, x1, y1, x2, y2): s.line(x1, y1, x2, y2, SOFT, 1.8); d = 6 if y2 > y1 else 0; s.o.append(f'<path d="M{x2 - (5 if d else 7)},{y2 - (7 if d else 5)}L{x2},{y2}L{x2 + (5 if d else -7)},{y2 - (7 if d else -5)}z" fill="{SOFT}"/>')
    def up(s, x, y1, y2): s.line(x, y1, x, y2, SOFT, 1.8); s.o.append(f'<path d="M{x - 5},{y2 + 7}L{x},{y2}L{x + 5},{y2 + 7}z" fill="{SOFT}"/>')
    def save(s, name): open(f"{ROOT}/docs/img/{name}", "w", encoding="utf-8", newline="\n").write("\n".join(s.o) + "\n</svg>\n")


def progression():
    log = open(E + "original-engine/prompt68-17-tokens.log").read(); steps = [float(v) for v in re.findall(r"^step \d+: ([\d.]+) s", log, re.M)]
    rows = [("Original engine", "first correct version, attention kept in RAM, 17 tokens", len(steps) / sum(steps)),
            ("Merged reference engine", "two fast cores, first cooling, 441 s, stopped by heat", Run("merged-reference-heat-stop").speed()),
            ("Corrected follow-up engine", "faster attention and output layer, new cooling, 30 min", Run("fixed-engine-thirty-minutes").speed()),
            ("First eight-core split", "slow cores take one uncached expert, one pass", Run("split-engine-full-pass").speed()),
            ("8-core engine, one hour", "two uncached experts and the attention gate", Run("8core-one-hour").speed()),
            ("8-core engine, best pass", "same engine, one pass", Run("8core-full-pass").speed())]
    s = Svg(900, 452, "Writing speed by engine stage", "Tokens per second while writing, same prompt. Prompt reading excluded.")
    x0, k, y = 330, 300, 92
    for v in (0, .5, 1, 1.5): s.line(x0 + v * k, 82, x0 + v * k, 404); s.text(x0 + v * k, 424, f"{v:g}", 12.5, anchor="middle")
    for name, how, v in rows:
        s.text(28, y + 15, name, 14.5, INK, weight=600); s.text(28, y + 32, how, 11.5)
        s.bar(x0, y + 4, v * k, 26, BLUE); s.text(x0 + v * k + 9, y + 22, f"{v:.3f}", 14.5, INK, weight=600); y += 52
    s.text(x0 + 1.5 * k, 442, "tokens per second", 12, anchor="end"); s.save("progression.svg")


def temps(name):
    r = Run(name); a = [(float(q["mono"]) - r.start, max(float(v) for k, v in q.items() if k.startswith("T_"))) for q in csv.DictReader(open(E + name + "/telemetry.csv"))]
    return r, [(t, c) for t, c in a if 0 <= t <= r.end["mono"] - r.start]


def hour():
    r, T = temps("8core-one-hour"); s = Svg(900, 560, "One hour without stopping", "8-core engine, stock clocks, 80 mm fan at 12 V. 5,062 tokens, all equal to the reference engine.")
    x = lambda t: 64 + t / 3600 * 800
    y = lambda c: 330 - (c - 30) / 60 * 220
    s.text(28, 92, "Hottest of five chip sensors, °C", 13, INK, weight=600)
    for c in (30, 50, 70, 90): s.line(64, y(c), 864, y(c)); s.text(56, y(c) + 4, c, 12, anchor="end")
    s.line(64, y(80), 864, y(80), ORANGE, 1.5, "6 4"); s.text(864, y(80) - 7, "80 °C limit set for the run", 12.5, INK, "end")
    s.path([(x(t), y(c)) for t, c in T], BLUE, 1.4); t, c = max(T, key=lambda q: q[1]); s.o.append(f'<circle cx="{x(t):.1f}" cy="{y(c):.1f}" r="4.5" fill="{BLUE}" stroke="{BG}" stroke-width="2"/>')
    s.text(x(t), y(c) - 10, f"peak {c:.1f}", 13, INK, "middle", 600)
    s.text(28, 376, "Tokens per second, each pass of the text", 13, INK, weight=600); z = lambda v: 510 - v / 2 * 116
    for v in (0, .5, 1, 1.5, 2): s.line(64, z(v), 864, z(v)); s.text(56, z(v) + 4, f"{v:g}", 12, anchor="end")
    for p in r.passes.values():
        a, b = p[0][2] - r.start, p[-1][2] - r.start; v = (len(p) - 1) / (b - a); s.path([(x(a), z(v)), (x(b), z(v))], BLUE, 5)
        if b - a > 100: s.text(x((a + b) / 2), z(v) - 10, f"{v:.2f}", 12.5, INK, "middle")
    for m in range(0, 61, 10): s.text(x(m * 60), 532, m, 12, anchor="middle")
    s.text(864, 550, "minutes. Gaps are prompt reading, about 28 s each", 12, anchor="end"); s.save("one-hour.svg")


def heat():
    s = Svg(900, 400, "The heat failure, and after", "Hottest chip sensor over the first ten minutes. Engine and cooling both changed between the two runs.")
    x = lambda t: 64 + t / 600 * 660
    y = lambda c: 340 - (c - 30) / 70 * 250
    for c in (30, 50, 70, 90): s.line(64, y(c), 724, y(c)); s.text(56, y(c) + 4, c, 12, anchor="end")
    for m in range(0, 11, 2): s.text(x(m * 60), 362, m, 12, anchor="middle")
    for name, c in (("merged-reference-heat-stop", ORANGE), ("8core-one-hour", BLUE)):
        r, T = temps(name); s.path([(x(t), y(v)) for t, v in T if t <= 600], c, 1.8)
    s.o.append(f'<circle cx="{x(441.3):.1f}" cy="{y(95.9):.1f}" r="5" fill="{ORANGE}" stroke="{BG}" stroke-width="2"/>')
    s.text(x(441.3) + 10, y(95.9) + 2, "stopped at 95.9 °C, 441 s", 13, INK, weight=600)
    s.text(736, y(84), "Merged reference engine", 12.5, INK, weight=600); s.text(736, y(84) + 17, "1.104 tok/s", 12.5)
    s.text(736, y(65), "8-core engine", 13.5, INK, weight=600); s.text(736, y(65) + 17, "1.556 tok/s over 1 hour", 12.5); s.text(736, y(65) + 33, "new heatsink, fan at 12 V", 12.5)
    s.text(724, 384, "minutes", 12, anchor="end"); s.save("heat.svg")


def architecture():
    s = Svg(900, 560, "How one token is computed", "All eight selected experts are always computed. The checkpoint stays compressed; only the busiest experts are unpacked in RAM.")
    B, O, N = "#e9f2fd", "#fdeee6", "#f5f6f8"
    def b(x, y, w, h, head, lines, f=N, c=SOFT):
        s.box(x, y, w, h, f, c); s.text(x + 14, y + 24, head, 14.5, INK, weight=600)
        for i, l in enumerate(lines): s.text(x + 14, y + 44 + 17 * i, l, 12.5)
    b(28, 84, 170, 84, "Token in", ["embedding row,", "decoded on use"]); s.arrow(198, 126, 232, 126)
    b(234, 84, 432, 84, "48 layer visits", ["layers 0–5 once, layers 6–17 three times, layers 18–23 once", "each visit: attention, then 8 of 128 experts"]); s.arrow(666, 126, 700, 126)
    b(702, 84, 170, 84, "Next token", ["200,058 scores;", "top word is exact"])
    s.arrow(450, 168, 450, 200); s.text(28, 216, "Inside one visit, while writing", 14.5, INK, weight=600)
    b(28, 232, 416, 178, "Two fast cores (Cortex-A76)", ["attention: 4- and 5-bit weights used while still packed", "experts found in the cache: 16 weights per instruction", "uncached experts beyond the two handed over", "router, mixing, output layer", "adds all eight results in a fixed order, so the", "answer does not depend on which core was faster"], B, BLUE)
    b(456, 232, 416, 178, "Six slow cores (Cortex-A55)", ["up to two uncached experts per visit:", "decoded from trellis code and multiplied in place", "the attention gate matrix", "", "while reading a message: a share of the expert and", "attention rows, handed out in small pieces"], O, ORANGE)
    s.up(236, 446, 412); s.up(664, 446, 412)
    b(28, 448, 416, 84, "Expert cache, 5.9 GB of RAM", ["about 740 of 3,072 experts, unpacked to 8 bits", "kept by how often and how recently they were used"])
    b(456, 448, 416, 84, "Checkpoint, 4.8 GB, memory-mapped", ["read-only; experts at 4 to 8 bits per 4 weights", "never expanded as a whole"])
    s.save("architecture.svg")


progression(); hour(); heat(); architecture()
