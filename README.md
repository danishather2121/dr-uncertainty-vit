# Uncertainty-Aware Vision Transformer for Cross-Dataset Diabetic Retinopathy Grading

Code for the paper "Uncertainty-Aware Vision Transformer with Explainable Attention for Cross-Dataset
Diabetic Retinopathy Grading". A ViT-S/16 (and a ResNet-50 reference) is fine-tuned on APTOS 2019 and tested
without retraining on Messidor-2 and IDRiD, with MC-dropout uncertainty, temperature scaling, selective
prediction and attention rollout.

## Files

| File | Purpose |
|---|---|
| `dr_uncertainty_vit.py` | Training and evaluation of one model and seed |
| `prepare_data.py` | Finds the three datasets on Kaggle and writes `cfg.json` |
| `summarize.py` | Collects all runs into `summary.json` |
| `make_figures.py` | Draws the result figures from `summary.json` |
| `run_all.sh` | The six runs of the paper, then summary and figures |
| `kaggle_notebook.ipynb` | The notebook exactly as it was run on Kaggle |
| `results/summary.json` | The results of the run reported in the paper |

## Data

- APTOS 2019 Blindness Detection (Kaggle competition; its rules must be accepted)
- Messidor-2: Kaggle dataset `mariaherrerot/messidor2preprocess` (1,744 graded images)
- IDRiD: Kaggle dataset `mariaherrerot/idrid-dataset` (455 graded images)

The datasets are not included. Please follow each provider's terms of use.

## Reproducing the paper on Kaggle

1. Create a notebook, import `kaggle_notebook.ipynb`, and switch on GPU (T4) and Internet.
2. Run all cells once in the interactive session so the three data sources are attached, then stop it.
3. Save the version with "Save & Run All (Commit)". The run in the paper took 36 minutes on one T4.

## Running elsewhere

Write a `cfg.json` that points to a label CSV and an image folder for each dataset:

```json
{"aptos":     {"csv": "train.csv", "img_dir": "train_images", "id_col": "id_code", "label_col": "diagnosis", "ext": ".png"},
 "messidor2": {"csv": "messidor_data.csv", "img_dir": "messidor2", "id_col": "id_code", "label_col": "diagnosis", "ext": ""},
 "idrid":     {"csv": "idrid_labels.csv", "img_dir": "idrid", "id_col": "id_code", "label_col": "diagnosis", "ext": ".jpg"}}
```

Then:

```bash
pip install -r requirements.txt
python dr_uncertainty_vit.py --datasets cfg.json --model vit_small_patch16_224 --seed 0 --out runs/vit_small_s0
python summarize.py && python make_figures.py
```

Use `python make_figures.py results/summary.json` to redraw the paper's figures without training.

## Notes

- Results change slightly between runs because GPU training is not fully deterministic.
- The temperature search in this version ran into its lower bound (0.05) for the ResNet-50, so its
  temperature-scaled outputs are not valid; the paper reports the ResNet-50 without temperature scaling.
- The seed also changes the APTOS train/validation/test split.
