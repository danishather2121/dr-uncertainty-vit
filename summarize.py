#!/usr/bin/env python3
"""Collect runs/*/results.json and the seed-0 predictions into summary.json (the file the paper's tables and figures use)."""
import json, glob, numpy as np
S = {"runs": {}}
for f in sorted(glob.glob("runs/*/results.json")):
    r = json.load(open(f)); S["runs"][f.split("/")[1]] = dict(T=r["temperature"], val=r["best_val_qwk"], results=r["results"])
d = "runs/vit_small_s0"; S["bins"] = {}; S["hist"] = {}
for f in sorted(glob.glob(d + "/pred_*.npz")):
    z = np.load(f); n = f.split("pred_")[1][:-4]
    conf, ok = z["p_mc"].max(1), z["p_mc"].argmax(1) == z["y"]; e = np.linspace(0, 1, 11); b = []
    for lo, hi in zip(e[:-1], e[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): b.append([round(float(conf[m].mean()), 4), round(float(ok[m].mean()), 4), int(m.sum())])
    S["bins"][n] = b
    S["hist"][n] = np.histogram(z["entropy"], bins=30, range=(0, 1.61))[0].tolist()
    cm = np.zeros((5, 5), int)
    for a, p in zip(z["y"], z["p_mc"].argmax(1)): cm[a, p] += 1
    S.setdefault("cm", {})[n] = cm.tolist()
print("<<<SUMMARY" + json.dumps(S, separators=(",", ":")) + "SUMMARY>>>")
json.dump(S, open("summary.json", "w"))

