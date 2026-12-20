#!/usr/bin/env python3
"""Draw the result figures of the paper (confusion matrices, reliability, entropy, selective prediction) from summary.json."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "summary.json"
S = json.load(open(path))
NAMES = {"aptos_test": "APTOS test", "messidor2": "Messidor-2", "idrid": "IDRiD"}
COL = {"aptos_test": "#1f6fb2", "messidor2": "#d1495b", "idrid": "#2a9d8f"}
plt.rcParams.update({"font.family": "serif", "font.size": 11})

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
for a, (k, n) in zip(ax, NAMES.items()):
    cm = np.array(S["cm"][k]); a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
    a.set_xticks(range(5)); a.set_yticks(range(5)); a.set_title(n, fontsize=11); a.set_xlabel("Predicted grade")
ax[0].set_ylabel("True grade"); fig.tight_layout(); fig.savefig("fig_confusion.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
for a, (k, n) in zip(ax, NAMES.items()):
    b = np.array(S["bins"][k]); a.plot([0, 1], [0, 1], "k--", lw=.8); a.plot(b[:, 0], b[:, 1], marker="o", ms=4, color=COL[k])
    a.set_title(n, fontsize=11); a.set_xlabel("Confidence"); a.set_xlim(0, 1); a.set_ylim(0, 1); a.grid(alpha=.3)
ax[0].set_ylabel("Accuracy"); fig.tight_layout(); fig.savefig("fig_reliability.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.0, 3.1)); e = np.linspace(0, 1.61, 31); c = (e[:-1] + e[1:]) / 2
for k, n in NAMES.items():
    h = np.array(S["hist"][k], float); h = h / h.sum() / (e[1] - e[0])
    ax.step(c, h, where="mid", color=COL[k], label=n, lw=1.5); ax.fill_between(c, h, step="mid", alpha=.12, color=COL[k])
ax.set_xlabel("Predictive entropy (nats)"); ax.set_ylabel("Density"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("fig_entropy.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for k, n in NAMES.items():
    R = [S["runs"][f"vit_small_s{s}"]["results"][k]["selective_entropy"] for s in range(3)]
    cov = [100 * d["coverage"] for d in R[0]]
    for a, key in zip(ax, ("qwk", "accuracy")):
        v = np.array([[d[key] for d in r] for r in R]); m, sd = v.mean(0), v.std(0, ddof=1)
        a.plot(cov, m, marker="o", ms=3.5, color=COL[k], label=n); a.fill_between(cov, m - sd, m + sd, color=COL[k], alpha=.15)
for a, t in zip(ax, ("Quadratic weighted kappa", "Accuracy")):
    a.set_xlabel("Coverage (%)"); a.set_ylabel(t); a.invert_xaxis(); a.grid(alpha=.3)
ax[0].legend(frameon=False, fontsize=9.5); fig.tight_layout(); fig.savefig("fig_selective.png", dpi=300); plt.close(fig)
print("figures written")
