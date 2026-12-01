# Robust Compositional Zero-Shot Learning with Adversarial Primitive Augmentation

CS 412 Machine Learning (UIC) — Final Project, Application Track
**Xinshuo Wang** (UIN 655193475) · single-member team

Compositional zero-shot learning (CZSL) recognizes *attribute–object* compositions (e.g. *wet street*) that never appear in training, by recombining primitives learned from seen pairs. This project reproduces **CoT** (Kim et al., *Hierarchical Visual Primitive Experts for Compositional Zero-Shot Learning*, ICCV 2023) and extends it with three components:

1. **Context-aware fusion module (CFM)** — composes the attribute and object features with convolution + self-attention instead of plain concatenation.
2. **Adversarial robustness enhancement module (AREM)** — perturbs the primitive features along the normalized loss gradient (FGSM-style, in feature space) during training and requires the classifiers to stay correct; training only, no inference cost.
3. **Fixed-threshold feasibility filter** — removes implausible pairs using ConceptNet scores and one fixed threshold.

## Reports

| Deliverable | PDF | Source |
|---|---|---|
| Proposal (Oct 1) | [proposal.pdf](reports/proposal/proposal.pdf) | [proposal.tex](reports/proposal/proposal.tex) |
| Intermediate report (Nov 1) | [intermediate_report.pdf](reports/intermediate/intermediate_report.pdf) | [intermediate_report.tex](reports/intermediate/intermediate_report.tex) |
| Final report (Dec 2) | [final_report.pdf](reports/final/final_report.pdf) | [final_report.tex](reports/final/final_report.tex) |

## Main results (closed world, test set, %)

| Method | UT-Zappos AUC | UT-Zappos HM | C-GQA AUC | C-GQA HM | MIT-States AUC | MIT-States HM |
|---|---|---|---|---|---|---|
| CoT (ICCV 23) | 34.8 | 48.7 | 5.1 | 17.5 | 7.8 | 23.2 |
| **Ours** | **41.9** | **56.0** | **7.5** | **22.2** | **11.9** | **27.5** |

Full comparison with ten published methods, open-world results and ablations are in the [final report](reports/final/final_report.pdf).

## Repository structure

```
code/
  models/cotadv2.py      # full model: CoT experts + CFM + AREM + feasibility scores
  models/*.py            # ViT-B/16 backbone, layers, word-embedding loading
  config/*.yml           # one config per dataset (UT-Zappos, MIT-States, C-GQA)
  dataset.py             # CompositionDataset (natural generalized splits)
  evaluator_ge.py        # generalized CZSL evaluation (S, U, HM, AUC)
  train.py / test.py     # training and evaluation
  demo.py / demo_gui.py  # command-line and desktop (Tkinter) demo
  npys/*_conceptnet.npy  # ConceptNet feasibility scores per dataset
reports/                 # proposal, intermediate report, final report (PDF + LaTeX)
```

## Usage

```bash
conda env create -f code/environment.yaml
conda activate cot
cd code
```

Put the datasets and word embeddings under `code/dataset/` (paths are set in `config/*.yml` and `models/word_embedding_utils.py`):

```
dataset/
  ut-zappos/   (compositional-split-natural/, images/, metadata_compositional-split-natural.t7)
  mit-states/
  cgqa-czsl/
  embedding/glove/glove.6B.300d.txt
  embedding/w2v/GoogleNews-vectors-negative300.bin
```

The splits follow Purushwalkam et al. (ICCV 2019) and Naeem et al. (CVPR 2021).

```bash
python train.py --cfg config/ut-zappos.yml                                   # train
python test.py  --cfg config/ut-zappos.yml --load logs/checkpoints/<ckpt>.pth  # evaluate
python demo_gui.py --load logs/checkpoints/<ckpt>.pth                         # desktop demo
python demo.py --random 10 --load logs/checkpoints/<ckpt>.pth                 # command-line demo
```

Model checkpoints and datasets are not included in this repository because of their size.

## Acknowledgement

The code builds on the public CoT code base ([HanjaeKim98/CoT](https://github.com/HanjaeKim98/CoT)), which in turn builds on [ExplainableML/czsl](https://github.com/ExplainableML/czsl), [nirat1606/OADis](https://github.com/nirat1606/OADis) and [lukemelas/PyTorch-Pretrained-ViT](https://github.com/lukemelas/PyTorch-Pretrained-ViT).
