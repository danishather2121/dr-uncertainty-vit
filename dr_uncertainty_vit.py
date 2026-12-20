#!/usr/bin/env python3
"""
Uncertainty-Aware Vision Transformer with Explainable Attention
for Cross-Dataset Diabetic Retinopathy Grading
-----------------------------------------------------------------
Train on APTOS 2019, test in-domain (held-out APTOS) and cross-dataset
(Messidor-2, IDRiD) with:
  * MC-dropout predictive uncertainty (entropy, mutual information)
  * temperature-scaled calibration (ECE, NLL, Brier)
  * selective prediction (performance vs. coverage, AURC)
  * attention-rollout explanations

Run on Kaggle (GPU T4, Internet ON for pretrained weights):
    !pip -q install timm
    !python dr_uncertainty_vit.py --model vit_small_patch16_224 --epochs 15
Baseline for the comparison table:
    !python dr_uncertainty_vit.py --model resnet50 --out runs/resnet50

EDIT the DATASETS paths below so they match the datasets you attached.
"""
import argparse, json, os, random, time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# ----------------------------------------------------------------------------
# Dataset registry -- EDIT THESE PATHS (or pass --datasets my_config.json)
# ----------------------------------------------------------------------------
DATASETS = {
    "aptos": dict(  # training source: kaggle.com/c/aptos2019-blindness-detection
        csv="/kaggle/input/aptos2019-blindness-detection/train.csv",
        img_dir="/kaggle/input/aptos2019-blindness-detection/train_images",
        id_col="id_code", label_col="diagnosis", ext=".png"),
    "messidor2": dict(  # external test: Messidor-2 with adjudicated grades
        csv="/kaggle/input/messidor2preprocess/messidor_data.csv",
        img_dir="/kaggle/input/messidor2preprocess/messidor-2/messidor-2/preprocess",
        id_col="id_code", label_col="diagnosis", ext=""),
    "idrid": dict(  # external test: IDRiD "B. Disease Grading" (train+test labels)
        csv="/kaggle/input/idrid-disease-grading/labels.csv",
        img_dir="/kaggle/input/idrid-disease-grading/images",
        id_col="Image name", label_col="Retinopathy grade", ext=".jpg"),
}
NUM_CLASSES = 5
GRADES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_table(cfg):
    df = pd.read_csv(cfg["csv"])
    df.columns = [c.strip() for c in df.columns]
    df = df[[cfg["id_col"], cfg["label_col"]]].dropna()
    df.columns = ["id", "label"]
    df["label"] = df["label"].astype(int)
    df = df[df.label.between(0, NUM_CLASSES - 1)]

    def resolve(i):
        i = str(i).strip()
        for cand in (i, i + cfg.get("ext", ""), i + ".png", i + ".jpg", i + ".jpeg", i + ".JPG", i + ".tif"):
            p = os.path.join(cfg["img_dir"], cand)
            if os.path.isfile(p):
                return p
        return None

    df["path"] = df["id"].map(resolve)
    missing = df.path.isna().sum()
    if missing:
        print(f"  [warn] {missing} images listed in {cfg['csv']} were not found and are skipped")
    return df.dropna(subset=["path"]).reset_index(drop=True)


def crop_fundus(img, tol=10):
    """Remove the black border around the retina and make the image square."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > tol
    if mask.any():
        ys, xs = np.where(mask)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return canvas


class FundusDS(Dataset):
    def __init__(self, df, name, size, train, cache_dir):
        self.df, self.size, self.train = df.reset_index(drop=True), size, train
        self.cache = Path(cache_dir) / name
        self.cache.mkdir(parents=True, exist_ok=True)
        self.load = int(size * 1.15)

    def __len__(self):
        return len(self.df)

    def raw(self, i):
        """Cropped, resized uint8 RGB image (cached on disk after first use)."""
        row = self.df.iloc[i]
        cp = self.cache / (Path(row.path).stem + f"_{self.load}.jpg")
        img = cv2.imread(str(cp)) if cp.exists() else None
        if img is None:
            img = cv2.imread(row.path)
            if img is None:
                raise FileNotFoundError(row.path)
            img = cv2.resize(crop_fundus(img), (self.load, self.load), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(cp), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        img, s, L = self.raw(i), self.size, self.load
        if self.train:
            ang, sc = random.uniform(-180, 180), random.uniform(0.9, 1.1)
            M = cv2.getRotationMatrix2D((L / 2, L / 2), ang, sc)
            img = cv2.warpAffine(img, M, (L, L))
            x0, y0 = random.randint(0, L - s), random.randint(0, L - s)
            img = img[y0:y0 + s, x0:x0 + s]
            if random.random() < 0.5: img = img[:, ::-1]
            if random.random() < 0.5: img = img[::-1]
            a, b = random.uniform(0.8, 1.2), random.uniform(-20, 20)  # contrast / brightness
            img = np.clip(img.astype(np.float32) * a + b, 0, 255)
        else:
            o = (L - s) // 2
            img = img[o:o + s, o:o + s]
        x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32) / 255.).permute(2, 0, 1)
        x = (x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
        return x, int(self.df.label[i])


def loader(ds, bs, shuffle, workers):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, drop_last=shuffle)


# ----------------------------------------------------------------------------
# Model, MC dropout, attention rollout
# ----------------------------------------------------------------------------
def is_vit(name):
    return any(k in name for k in ("vit", "deit"))


def build_model(name, pretrained, p_drop):
    kw = dict(pretrained=pretrained, num_classes=NUM_CLASSES, drop_rate=p_drop)
    if is_vit(name):
        kw.update(proj_drop_rate=p_drop, drop_path_rate=0.1)
    return timm.create_model(name, **kw)


def enable_mc_dropout(model):
    """Eval mode everywhere except nn.Dropout layers, which stay stochastic."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def collect_logits(model, dl, dev, mc_passes=0):
    """Returns labels and logits. mc_passes=0 -> [N,C]; else -> [T,N,C]."""
    if mc_passes:
        enable_mc_dropout(model)
    else:
        model.eval()
    ys, outs = [], []
    for x, y in dl:
        x = x.to(dev, non_blocking=True)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            if mc_passes:
                o = torch.stack([model(x).float() for _ in range(mc_passes)])
            else:
                o = model(x).float()
        outs.append(o.cpu()); ys.append(y)
    model.eval()
    return torch.cat(ys).numpy(), torch.cat(outs, dim=1 if mc_passes else 0)


@torch.no_grad()
def attention_rollout(model, x):
    """Attention rollout (Abnar & Zuidema, 2020) for a timm ViT. x: [1,3,H,W] -> [h,w] map in [0,1]."""
    attns, hooks = [], []
    for blk in model.blocks:
        blk.attn.fused_attn = False  # make timm compute the explicit attention matrix
        hooks.append(blk.attn.attn_drop.register_forward_hook(lambda m, i, o: attns.append(o.float().cpu())))
    model.eval(); model(x)
    for h in hooks: h.remove()
    n = attns[0].shape[-1]
    R = torch.eye(n)
    for a in attns:
        a = a[0].mean(0) + torch.eye(n)          # average heads, add residual connection
        R = (a / a.sum(-1, keepdim=True)) @ R
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    m = R[0, n_prefix:]
    g = int(round(m.numel() ** 0.5))
    m = m.reshape(g, g).numpy()
    return (m - m.min()) / (m.max() - m.min() + 1e-8)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def fit_temperature(logits, y):
    T = torch.ones(1, requires_grad=True)
    y = torch.as_tensor(y)
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T.clamp(min=0.05), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(T.detach().clamp(min=0.05))


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(-1)


def ece_score(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def safe_auc(t, s):
    return float(roc_auc_score(t, s)) if len(np.unique(t)) == 2 else float("nan")


def classification_metrics(p, y):
    pred = p.argmax(1)
    return dict(
        accuracy=float(accuracy_score(y, pred)),
        qwk=float(cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(NUM_CLASSES)))),
        macro_f1=float(f1_score(y, pred, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)),
        referable_auc=safe_auc(y >= 2, p[:, 2:].sum(1)),
        nll=float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()),
        brier=float(((p - np.eye(NUM_CLASSES)[y]) ** 2).sum(1).mean()),
        ece=ece_score(p, y))


def selective_curve(p, y, unc, coverages=np.linspace(1.0, 0.5, 11)):
    """Keep the most certain fraction of cases, refer the rest to a clinician."""
    order, pred = np.argsort(unc), p.argmax(1)
    rows = []
    for c in coverages:
        k = max(int(round(c * len(y))), 2)
        idx = order[:k]
        rows.append(dict(coverage=float(c), accuracy=float((pred[idx] == y[idx]).mean()),
                         qwk=float(cohen_kappa_score(y[idx], pred[idx], weights="quadratic",
                                                     labels=list(range(NUM_CLASSES))))))
    # area under the risk-coverage curve over all coverages (lower is better)
    err = (pred != y)[order].astype(float)
    aurc = float((np.cumsum(err) / np.arange(1, len(y) + 1)).mean())
    return rows, aurc


def evaluate(name, model, dl, dev, T, mc_passes, out):
    y, det = collect_logits(model, dl, dev)
    _, mc = collect_logits(model, dl, dev, mc_passes)
    res = {"n": int(len(y))}
    p_raw = F.softmax(det, -1).numpy()
    p_det = F.softmax(det / T, -1).numpy()
    p_all = F.softmax(mc / T, -1).numpy()            # [T,N,C]
    p_mc = p_all.mean(0)
    H = entropy(p_mc)                                # total predictive uncertainty
    MI = H - entropy(p_all).mean(0)                  # epistemic part (BALD)
    res["deterministic_uncalibrated"] = classification_metrics(p_raw, y)
    res["deterministic_temp_scaled"] = classification_metrics(p_det, y)
    res["mc_dropout_temp_scaled"] = classification_metrics(p_mc, y)
    wrong = p_mc.argmax(1) != y
    res["uncertainty"] = dict(
        mean_entropy=float(H.mean()), mean_mutual_info=float(MI.mean()),
        error_detection_auroc_entropy=safe_auc(wrong, H),
        error_detection_auroc_mutual_info=safe_auc(wrong, MI),
        error_detection_auroc_maxprob_deterministic=safe_auc(p_det.argmax(1) != y, 1 - p_det.max(1)))
    res["selective_entropy"], res["aurc_entropy"] = selective_curve(p_mc, y, H)
    res["selective_maxprob_deterministic"], res["aurc_maxprob_deterministic"] = \
        selective_curve(p_det, y, 1 - p_det.max(1))
    np.savez_compressed(out / f"pred_{name}.npz", y=y, p_det=p_det, p_mc=p_mc, entropy=H, mi=MI)
    return res, dict(y=y, p=p_mc, H=H)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def make_figures(results, raw, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for n, r in results.items():
        c = [d["coverage"] for d in r["selective_entropy"]]
        ax[0].plot(c, [d["qwk"] for d in r["selective_entropy"]], marker="o", label=n)
        ax[1].plot(c, [d["accuracy"] for d in r["selective_entropy"]], marker="o", label=n)
    for a, t in zip(ax, ["Quadratic weighted kappa", "Accuracy"]):
        a.set_xlabel("Coverage (fraction of cases auto-graded)"); a.set_ylabel(t)
        a.invert_xaxis(); a.grid(alpha=.3); a.legend()
    fig.tight_layout(); fig.savefig(out / "fig_selective_prediction.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for n, d in raw.items():
        ax.hist(d["H"], bins=30, alpha=.5, density=True, label=n)
    ax.set_xlabel("Predictive entropy (MC dropout)"); ax.set_ylabel("Density"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_entropy_shift.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, len(raw), figsize=(4 * len(raw), 4), squeeze=False)
    for a, (n, d) in zip(ax[0], raw.items()):
        conf, ok = d["p"].max(1), d["p"].argmax(1) == d["y"]
        edges = np.linspace(0, 1, 11)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.any(): xs.append(conf[m].mean()); ys.append(ok[m].mean())
        a.plot([0, 1], [0, 1], "k--", lw=1); a.plot(xs, ys, marker="o")
        a.set_title(f"{n} (ECE={results[n]['mc_dropout_temp_scaled']['ece']:.3f})")
        a.set_xlabel("Confidence"); a.set_ylabel("Accuracy")
    fig.tight_layout(); fig.savefig(out / "fig_reliability.png", dpi=200); plt.close(fig)


def attention_figure(name, model, ds, raw, dev, out, n_show=6):
    """Rollout overlays for the most certain and the most uncertain test images."""
    order = np.argsort(raw["H"])
    picks = list(order[:n_show // 2]) + list(order[-(n_show - n_show // 2):])
    fig, ax = plt.subplots(2, len(picks), figsize=(3 * len(picks), 6.4), squeeze=False)
    for j, i in enumerate(picks):
        x, y = ds[int(i)]
        amap = attention_rollout(model, x[None].to(dev))
        img = (x * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)).permute(1, 2, 0).numpy().clip(0, 1)
        amap = cv2.resize(amap, img.shape[:2][::-1], interpolation=cv2.INTER_CUBIC)
        ax[0, j].imshow(img)
        ax[0, j].set_title(f"true: {GRADES[y]} | pred: {GRADES[int(raw['p'][i].argmax())]}\n"
                           f"entropy = {raw['H'][i]:.2f}", fontsize=9)
        ax[1, j].imshow(img); ax[1, j].imshow(amap, cmap="jet", alpha=.45)
        ax[0, j].axis("off"); ax[1, j].axis("off")
    fig.suptitle(f"{name}: attention rollout (left: most certain, right: most uncertain)")
    fig.tight_layout(); fig.savefig(out / f"fig_attention_{name}.png", dpi=180); plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_small_patch16_224")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--datasets", default=None, help="JSON file overriding the DATASETS dict")
    ap.add_argument("--train-on", default="aptos")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mc-passes", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/vit_small")
    a = ap.parse_args()

    seed_all(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfgs = json.load(open(a.datasets)) if a.datasets else DATASETS
    print(f"device={dev}  model={a.model}")

    # ---- data: stratified 70/10/20 split of the source set; other sets are test-only
    src = load_table(cfgs[a.train_on])
    trv, te = train_test_split(src, test_size=0.2, stratify=src.label, random_state=a.seed)
    tr, va = train_test_split(trv, test_size=0.125, stratify=trv.label, random_state=a.seed)
    print(f"{a.train_on}: train={len(tr)} val={len(va)} test={len(te)}")
    cache = out.parent / "cache"
    mk = lambda df, n, train=False: FundusDS(df, n, a.img_size, train, cache)
    dl_tr = loader(mk(tr, a.train_on, True), a.bs, True, a.workers)
    dl_va = loader(mk(va, a.train_on), a.bs * 2, False, a.workers)
    tests = {f"{a.train_on}_test": mk(te, a.train_on)}
    for n, c in cfgs.items():
        if n != a.train_on:
            try:
                df = load_table(c)
                if len(df) < 10:
                    raise RuntimeError(f"only {len(df)} usable images found")
                tests[n] = mk(df, n); print(f"{n}: external test n={len(df)}")
            except Exception as e:
                print(f"  [skip] {n}: {e}")

    # ---- model and optimisation
    model = build_model(a.model, not a.no_pretrained, a.dropout).to(dev)
    counts = np.bincount(tr.label, minlength=NUM_CLASSES)
    w = torch.tensor((counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    best, history = -1, []
    for ep in range(a.epochs):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        yv, lv = collect_logits(model, dl_va, dev)
        m = classification_metrics(F.softmax(lv, -1).numpy(), yv)
        history.append(dict(epoch=ep + 1, train_loss=tot / len(dl_tr), val_qwk=m["qwk"], val_acc=m["accuracy"]))
        print(f"ep {ep + 1:02d}  loss {tot / len(dl_tr):.4f}  val_qwk {m['qwk']:.4f}  "
              f"val_acc {m['accuracy']:.4f}  ({time.time() - t0:.0f}s)")
        if m["qwk"] > best:
            best = m["qwk"]; torch.save(model.state_dict(), out / "best.pt")

    # ---- evaluation with the best checkpoint
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    yv, lv = collect_logits(model, dl_va, dev)
    T = fit_temperature(lv, yv)
    print(f"best val QWK {best:.4f}; temperature T={T:.3f}")
    results, raw = {}, {}
    for n, ds in tests.items():
        results[n], raw[n] = evaluate(n, model, loader(ds, a.bs * 2, False, a.workers), dev, T, a.mc_passes, out)
        r = results[n]["mc_dropout_temp_scaled"]
        print(f"[{n}] n={results[n]['n']}  QWK {r['qwk']:.4f}  acc {r['accuracy']:.4f}  "
              f"AUC(ref) {r['referable_auc']:.4f}  ECE {r['ece']:.4f}  "
              f"AURC {results[n]['aurc_entropy']:.4f}")
    json.dump(dict(args=vars(a), temperature=T, best_val_qwk=best, history=history, results=results),
              open(out / "results.json", "w"), indent=2)
    make_figures(results, raw, out)
    if is_vit(a.model):
        for n, ds in tests.items():
            attention_figure(n, model, ds, raw[n], dev, out)

    rows = []
    for n, r in results.items():
        for k in ("deterministic_uncalibrated", "deterministic_temp_scaled", "mc_dropout_temp_scaled"):
            rows.append(dict(dataset=n, method=k, **r[k]))
    pd.DataFrame(rows).round(4).to_csv(out / "table_main.csv", index=False)
    print(f"\nAll outputs written to {out}/")


if __name__ == "__main__":
    main()
