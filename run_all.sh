#!/usr/bin/env bash
# Reproduces the six training runs of the paper (ViT-S/16 and ResNet-50, seeds 0-2).
set -e
python prepare_data.py
python dr_uncertainty_vit.py --datasets cfg.json --model vit_small_patch16_224 --seed 0 --out runs/vit_small_s0
python dr_uncertainty_vit.py --datasets cfg.json --model vit_small_patch16_224 --seed 1 --out runs/vit_small_s1
python dr_uncertainty_vit.py --datasets cfg.json --model vit_small_patch16_224 --seed 2 --out runs/vit_small_s2
python dr_uncertainty_vit.py --datasets cfg.json --model resnet50 --seed 0 --out runs/resnet50_s0
python dr_uncertainty_vit.py --datasets cfg.json --model resnet50 --seed 1 --out runs/resnet50_s1
python dr_uncertainty_vit.py --datasets cfg.json --model resnet50 --seed 2 --out runs/resnet50_s2
python summarize.py
python make_figures.py
