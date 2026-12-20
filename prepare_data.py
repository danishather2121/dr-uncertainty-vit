#!/usr/bin/env python3
"""Locate the three datasets on Kaggle, match labels to image files and write cfg.json.

Run inside a Kaggle notebook with Internet on. The APTOS 2019 competition rules must be accepted on the account,
and the three sources must be attached once in an interactive session before a background ("Save & Run All") run.
Outside Kaggle, write cfg.json by hand (see README.md).
"""
import kagglehub, os, json, pandas as pd
from pathlib import Path
roots = {
    "aptos": kagglehub.competition_download("aptos2019-blindness-detection"),
    "messidor2": kagglehub.dataset_download("mariaherrerot/messidor2preprocess"),
    "idrid": kagglehub.dataset_download("mariaherrerot/idrid-dataset"),
}
LAB = ["diagnosis", "adjudicated_dr_grade", "retinopathy grade", "dr_grade", "level", "label"]
IDC = ["id_code", "image_id", "image name", "image", "id", "filename", "name"]
IMG = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
cfg = {}
for name, root in roots.items():
    print("==", name, root)
    imgs = {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in IMG: imgs.setdefault(p.stem.lower(), str(p))
    rows = []
    for c in sorted(Path(root).rglob("*.csv")):
        if c.name.lower().startswith(("sample", "test")): continue  # unlabeled competition test files
        df = pd.read_csv(c); df.columns = [str(x).strip() for x in df.columns]
        low = {x.lower(): x for x in df.columns}
        lab = next((low[k] for k in LAB if k in low), None)
        idc = next((low[k] for k in IDC if k in low), None)
        print("  csv", c.relative_to(root), list(df.columns)[:6], "->", idc, lab)
        if lab is None or idc is None: continue
        d = df[[idc, lab]].dropna()
        for i, y in zip(d[idc], d[lab]):
            p = imgs.get(Path(str(i).strip()).stem.lower())
            if p: rows.append((p, int(y)))
    out = pd.DataFrame(rows, columns=["path", "label"]).drop_duplicates("path")
    out.to_csv(f"/kaggle/working/data_{name}.csv", index=False)
    print("  images on disk:", len(imgs), "| labelled & found:", len(out), "| grades:", out.label.value_counts().sort_index().to_dict())
    assert len(out) >= 100, name
    cfg[name] = dict(csv=f"/kaggle/working/data_{name}.csv", img_dir="/", id_col="path", label_col="label", ext="")
json.dump(cfg, open("cfg.json", "w"))
import torch; print("GPU:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
