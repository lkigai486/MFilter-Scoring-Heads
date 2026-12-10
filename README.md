# MFilter: Scoring-Head Experiments

**The original MFilter paper was accepted to ACCV 2026 (CCF-C).**
[Read the paper on arXiv](https://arxiv.org/abs/2611.37076) ·
[ACCV conference program, poster P1-56](https://accv2026.org/conference-program/)

Paper authors: Xinpeng Zhu, Zhixiong Zhang, and Wentao Cheng.  
Repository maintainer: [@lkigai486](https://github.com/lkigai486).

## What this repository tests

MFilter scores candidate keypoint matches before geometric estimation.
Our course project asks a narrower question: if the input features and
retained match count stay fixed, does changing the scoring head improve
homography estimation?

We compare four heads on the same 31 endpoint features: the original MLP,
a 1D convolutional head, the same convolutional head with residual
connections, and a dense head with residual connections. These additional
experiments are the course extension, not results claimed by the accepted paper.

## Results on HPatches

All heads were evaluated on 100 held-out image pairs from 20 sequences.
Higher H-AUC@5 is better.

| Scoring head | Parameters | Archived H-AUC@5 | R01 checkpoint replay |
|---|---:|---:|---:|
| MLP | 6,273 | 54.29% | 58.08% |
| 1D convolution + residual | 4,113 | 56.44% | 52.56% |

The convolutional residual head used fewer parameters. It scored higher
in the archived comparison, but the ordering reversed when we replayed
the R01 checkpoints. The archived MLP value is from one run; the archived
convolutional residual value is a three-run mean. We therefore do not
claim a consistent accuracy gain.

## Verify the archived results

From the repository root, run:

```bash
python run.py check
```

This check uses Python’s standard library: no GPU, pretrained weights,
or dataset download is required. It recomputes metrics from 1,400
pair-level records across 14 evaluations. It does not retrain the models.

## Data and attribution

The scoring heads use features from [HPatches](https://hpatches.github.io/),
[ScanNet](https://github.com/ScanNet/ScanNet), and
[MegaDepth](https://www.cs.cornell.edu/projects/megadepth/).
The table above reports HPatches homography results only.
Raw images and the training feature cache are not redistributed here.

If you build on MFilter, cite the linked ACCV paper. The bundled XFeat
source retains its upstream license and notices.
