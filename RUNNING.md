# Running the scoring heads

`python run.py check` is fully offline. The archived metrics and pair records it reads are tracked under `results/`. `results/local_replay_r01.csv` is a separate replay, not another training seed.

For fitting or image evaluation, create a Python 3.11 environment and install `python -m pip install -r requirements.txt`. The commands below run from the repository root. They use inputs you supply; no private dataset, checkpoint or feature cache is included. Use a fresh output directory each time.

## Train a head

Place `features.npz` and `features_manifest.json` from your prepared dataset in the same directory. The cache includes `X_train`, `X_val`, `X_test` (31 endpoint features per row), the corresponding binary `y_*` arrays, and `feature_cols`. The feature order is defined in `code/model/accelerated_features/modules/xfeat_mselect.py`. The course submission includes additional preparation instructions.

```sh
python run.py train --head conv_res --data /path/to/cache --device cpu --train-only --out outputs/refit
```

Head choices: `mlp`, `conv`, `conv_res`, `res`, or `all`.

## Evaluate on held-out HPatches sequences

Download the HPatches sequences release from the dataset provider. Place the XFeat backbone weights from the upstream XFeat release in `code/model/weights/base_xfeat/xfeat.pt`. Supply a trained head directory containing `m_head.pt` and `scaler.joblib` (for example from the previous command). Only load weights and scalers from trusted sources.

```sh
python code/tools/prepare_hpatches_test.py extract --archive /path/to/hpatches.zip --splits data/splits/test_seqs.txt --out data/hpatches_test_20
python run.py eval --head conv_res --weights outputs/refit/conv_res/R01 --images data/hpatches_test_20 --device cpu --out outputs/eval
```
