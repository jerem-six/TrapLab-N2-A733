# SPDX-License-Identifier: Apache-2.0
"""compare_logits.py NAME=file ... : top 5 of each run and every pairwise error. Files: raw f32 or .npy (200058 values)."""
import sys
import numpy as np
runs = [(n, (np.load(p) if p.endswith(".npy") else np.fromfile(p, "<f4")).reshape(-1).astype("f8")) for n, p in (a.split("=", 1) for a in sys.argv[1:])]
for n, x in runs:
    top = np.argsort(-x, kind="stable")[:5]
    print(f"{n}: {x.size} logits, nonfinite {int((~np.isfinite(x)).sum())}, top 5", [(int(i), round(float(x[i]), 4)) for i in top])
for i, (a, x) in enumerate(runs):
    for b, y in runs[i + 1:]:
        d = x - y
        print(f"{a} vs {b}: relL2={np.linalg.norm(d) / np.linalg.norm(y):.3e} maxabs={np.abs(d).max():.3e} RMSE={np.sqrt((d * d).mean()):.3e} "
              f"cosine={x @ y / np.linalg.norm(x) / np.linalg.norm(y):.9f}")
