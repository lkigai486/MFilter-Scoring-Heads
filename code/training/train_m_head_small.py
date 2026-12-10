#!/usr/bin/env python3


from __future__ import annotations

import argparse
import secrets
import json
import random
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def _collated_batch(batch):
    return batch


class BatchedTensorDataset(TensorDataset):
    """Gather the same sampler indices by batch instead of visiting individual rows."""

    def __getitems__(self, indices):
        return tuple(t[indices] for t in self.tensors)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=["train", "profile", "features", "build-multi", "train-manifest"],
        default="train",
    )
    p.add_argument(
        "--package-root",
        default='code/model',
    )
    p.add_argument(
        "--hpatches-root",
        default='raw/hpatches',
    )
    p.add_argument("--out-dir", default='outputs/training')
    p.add_argument("--train-seq", type=int, default=80)
    p.add_argument("--val-seq", type=int, default=16)
    p.add_argument("--test-seq", type=int, default=20)
    p.add_argument("--max-pairs-per-split", type=int, default=-1)
    p.add_argument("--top-k", type=int, default=4096)
    p.add_argument("--geom-thr", type=float, default=3.0)
    p.add_argument("--max-pos-per-pair", type=int, default=256)
    p.add_argument("--max-neg-per-pair", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--model-type", choices=["mlp", "conv1d", "residual_dense"], default="mlp")
    p.add_argument("--conv-c1", type=int, default=8)
    p.add_argument("--conv-c2", type=int, default=16)
    p.add_argument("--conv-kernel", type=int, default=5)
    p.add_argument("--dense-rank", type=int, default=argparse.SUPPRESS, help="Rank of nonconvolutional feature-position maps; 11 matches the default full head budget to 2 parameters")
    p.add_argument("--conv-pool", choices=["max", "avg", "none"], default="max")
    p.add_argument("--conv-interaction", choices=["none", "se"], default="none")
    p.add_argument("--conv-residual", action="store_true")
    p.add_argument("--conv-no-skip", action="store_true", help="Remove only the two skip additions")
    p.add_argument("--feature-order-seed", type=int, help="Use one fixed permutation of cached input columns")
    p.add_argument("--vectorized-batches", action="store_true", help="Batch gathers preserve the DataLoader sampler")
    p.add_argument("--skip-inference-check", action="store_true", help="Train from cache without raw HPatches images")
    p.add_argument("--report-cache-test", action="store_true", help="Report cache test AP after selecting the checkpoint on validation AP")
    p.add_argument("--conv-multi-scale", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument(
        "--source-mix",
        default="hpatches:0.20,scannet1500:0.40,megadepth1500:0.40",
        help="Relative sampling weights for train/val/test, e.g. hpatches:0.2,scannet1500:0.4,megadepth1500:0.4",
    )
    p.add_argument("--scannet-root", default='raw')
    p.add_argument("--megadepth-root", default='raw/megadepth')
    p.add_argument(
        "--megadepth-json",
        default='data/megadepth1500.json',
    )
    p.add_argument(
        "--hpatches-features",
        default='outputs/hpatches/features.npz',
    )
    p.add_argument("--features-npz", default=None, help="npz to read in train-manifest mode")
    p.add_argument("--manifest", default=None, help="manifest json to read in train-manifest mode")
    args = p.parse_args()
    if args.seed is None:
        args.seed = secrets.randbits(30)
    return args


def setup_imports(package_root: str):
    pkg = Path(package_root)
    accel = pkg / "accelerated_features"
    for path in (str(accel), str(pkg)):
        if path not in sys.path:
            sys.path.insert(0, path)
    return pkg, accel


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(name)
    return torch.device("cpu")


def build_frozen_xfeat(xfeat_cls, device: torch.device, top_k: int):
    model = xfeat_cls(top_k=top_k)
    model.dev = device
    model.net.to(device).eval()
    for param in model.net.parameters():
        param.requires_grad_(False)
    return model


def pair_feature_helper(xfeat_mfilter, feature_cols):
    helper = object.__new__(xfeat_mfilter.XFeatMFilter)
    helper.feature_cols = list(feature_cols)
    return helper


def parse_source_mix(text):
    mix = {}
    for item in str(text).split(","):
        if not item.strip():
            continue
        name, value = item.split(":")
        mix[name.strip()] = float(value)
    if not mix or any(v <= 0 for v in mix.values()):
        raise ValueError(f"Invalid --source-mix: {text}")
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()}


def pose_inlier_labels(k0, k1, K0, K1, thr_px):
    if len(k0) < 8:
        return None
    K0 = np.asarray(K0, dtype=np.float64)
    K1 = np.asarray(K1, dtype=np.float64)
    p0 = (k0.astype(np.float64) - K0[:2, 2]) / np.array([K0[0, 0], K0[1, 1]])
    p1 = (k1.astype(np.float64) - K1[:2, 2]) / np.array([K1[0, 0], K1[1, 1]])
    f_mean = float(np.mean([K0[0, 0], K0[1, 1], K1[0, 0], K1[1, 1]]))
    try:
        E, mask = cv2.findEssentialMat(
            p0.astype(np.float32), p1.astype(np.float32),
            focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC,
            prob=0.999, threshold=float(thr_px) / max(f_mean, 1.0), maxIters=10000,
        )
    except cv2.error:
        return None
    if E is None or mask is None:
        return None
    y = (mask.ravel() > 0).astype(np.float32)
    return y if y.sum() > 0 else None


@torch.inference_mode()
def features_with_labels(xfeat, helper, mf, img0, img1, y, args, rng, outs=None):
    basic_fn = mf._basic_features
    pair_fn = mf.XFeatMFilter._pair_features_one_side

    if outs is None:
        out0 = xfeat.detectAndCompute(xfeat.parse_input(img0), top_k=args.top_k)[0]
        out1 = xfeat.detectAndCompute(xfeat.parse_input(img1), top_k=args.top_k)[0]
    else:
        out0, out1 = outs
    idx0, idx1 = xfeat.match(out0["descriptors"], out1["descriptors"], min_cossim=-1)
    if int(len(idx0)) == 0:
        return None

    b0 = basic_fn(
        out0["keypoints"].detach().cpu().numpy(),
        out0["scores"].detach().cpu().numpy(),
        out0["descriptors"].detach().cpu().numpy(),
        img0.shape,
    )
    b1 = basic_fn(
        out1["keypoints"].detach().cpu().numpy(),
        out1["scores"].detach().cpu().numpy(),
        out1["descriptors"].detach().cpu().numpy(),
        img1.shape,
    )
    sim01 = out0["descriptors"] @ out1["descriptors"].t()
    df0 = pair_fn(helper, b0, b1, sim01)
    df1 = pair_fn(helper, b1, b0, sim01.t())

    i0 = idx0.detach().cpu().numpy()
    i1 = idx1.detach().cpu().numpy()
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return None
    if len(pos_idx) > args.max_pos_per_pair:
        pos_idx = rng.choice(pos_idx, args.max_pos_per_pair, replace=False)
    if len(neg_idx) > args.max_neg_per_pair:
        neg_idx = rng.choice(neg_idx, args.max_neg_per_pair, replace=False)
    keep = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(keep)

    cols = helper.feature_cols
    X0 = df0.iloc[i0[keep]][cols].to_numpy(np.float32)
    X1 = df1.iloc[i1[keep]][cols].to_numpy(np.float32)
    X = np.concatenate([X0, X1], axis=0)
    y_keep = np.concatenate([y[keep], y[keep]])
    return np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6), y_keep


def extract_pair_features(xfeat, helper, mf, img0, img1, H, args, device, rng):
    out0 = xfeat.detectAndCompute(xfeat.parse_input(img0), top_k=args.top_k)[0]
    out1 = xfeat.detectAndCompute(xfeat.parse_input(img1), top_k=args.top_k)[0]
    idx0, idx1 = xfeat.match(out0["descriptors"], out1["descriptors"], min_cossim=-1)
    if int(len(idx0)) == 0:
        return None
    k0 = out0["keypoints"].detach().cpu().numpy()[idx0.detach().cpu().numpy()]
    k1 = out1["keypoints"].detach().cpu().numpy()[idx1.detach().cpu().numpy()]
    H32 = np.asarray(H, dtype=np.float32)
    proj = cv2.perspectiveTransform(k0.reshape(-1, 1, 2).astype(np.float32), H32).reshape(-1, 2)
    err = np.linalg.norm(proj - k1.astype(np.float32), axis=1)
    y = (err < args.geom_thr).astype(np.float32)
    return features_with_labels(xfeat, helper, mf, img0, img1, y, args, rng, outs=(out0, out1))


def extract_pair_features_pose(xfeat, helper, mf, img0, img1, K0, K1, args, rng):
    out0 = xfeat.detectAndCompute(xfeat.parse_input(img0), top_k=args.top_k)[0]
    out1 = xfeat.detectAndCompute(xfeat.parse_input(img1), top_k=args.top_k)[0]
    idx0, idx1 = xfeat.match(out0["descriptors"], out1["descriptors"], min_cossim=-1)
    if int(len(idx0)) == 0:
        return None
    k0 = out0["keypoints"].detach().cpu().numpy()[idx0.detach().cpu().numpy()]
    k1 = out1["keypoints"].detach().cpu().numpy()[idx1.detach().cpu().numpy()]
    y = pose_inlier_labels(k0, k1, K0, K1, args.geom_thr)
    if y is None:
        return None
    return features_with_labels(xfeat, helper, mf, img0, img1, y, args, rng, outs=(out0, out1))


def collect_split(seqs, split_name, hpatches_root, xfeat, helper, mf, args, device):
    rng = np.random.default_rng(args.seed + {"train": 0, "val": 1, "test": 2}[split_name])
    xs, ys = [], []
    used_pairs = 0
    for seq in seqs:
        ref = seq / "1.ppm"
        if not ref.exists():
            continue
        img0 = cv2.imread(str(ref), cv2.IMREAD_COLOR)
        if img0 is None:
            continue
        for j in range(2, 7):
            img_path = seq / f"{j}.ppm"
            h_path = seq / f"H_1_{j}"
            if not img_path.exists() or not h_path.exists():
                continue
            img1 = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            H = np.loadtxt(str(h_path)).astype(np.float64)
            result = extract_pair_features(xfeat, helper, mf, img0, img1, H, args, device, rng)
            used_pairs += 1
            if result is not None:
                xs.append(result[0])
                ys.append(result[1])
            if args.max_pairs_per_split > 0 and used_pairs >= args.max_pairs_per_split:
                break
        if args.max_pairs_per_split > 0 and used_pairs >= args.max_pairs_per_split:
            break
    if not xs:
        raise RuntimeError(f"No usable matches collected for split={split_name}")
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    print(f"[{split_name}] sequences={len(seqs)} pairs={used_pairs} rows={len(y)} pos_ratio={y.mean():.4f}")
    return X, y


def resolve_megadepth_image(root, name):
    root = Path(root)
    direct = root / name
    if direct.exists():
        return direct
    parts = Path(name).parts
    if "Undistorted_SfM" in parts and "images" in parts:
        try:
            i = parts.index("Undistorted_SfM")
            scene = parts[i + 1]
            j = parts.index("images")
            candidate = root / "images" / scene / Path(*parts[j + 1:])
            if candidate.exists():
                return candidate
        except Exception:
            pass
    fname = Path(name).name
    matches = sorted((root / "images").glob(f"*/{fname}"))[:5] if (root / "images").exists() else []
    for candidate in matches:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot resolve MegaDepth image: {name}")


def load_scannet_pairs(args):
    root = Path(args.scannet_root)
    if not root.exists():
        raise FileNotFoundError(f"ScanNet root not found: {root}")
    gt_candidates = list(root.rglob("test.npz"))
    if not gt_candidates:
        raise FileNotFoundError(f"test.npz not found under {root}")
    gt_path = gt_candidates[0]
    inner = root / "scannet_test_1500" if (root / "scannet_test_1500").exists() else root
    names = np.load(gt_path)["name"]
    records = []
    for row in names:
        scene = f"scene{int(row[0]):04d}_{int(row[1]):02d}"
        image0 = str(int(row[2]))
        image1 = str(int(row[3]))
        img0 = inner / scene / "color" / f"{image0}.jpg"
        img1 = inner / scene / "color" / f"{image1}.jpg"
        K_path = inner / scene / "intrinsic" / "intrinsic_color.txt"
        if not (img0.exists() and img1.exists() and K_path.exists()):
            continue
        K = np.loadtxt(str(K_path)).astype(np.float64)
        records.append({
            "key": f"scannet:{scene}|{image0}-{image1}",
            "image0": str(img0), "image1": str(img1),
            "K0": K, "K1": K,
        })
    return records


def load_megadepth_pairs(args):
    json_path = Path(args.megadepth_json)
    data = json.loads(json_path.read_text())
    root = Path(args.megadepth_root)
    records = []
    for i, pair in enumerate(data):
        try:
            img0 = resolve_megadepth_image(root, pair["pair_names"][0])
            img1 = resolve_megadepth_image(root, pair["pair_names"][1])
        except FileNotFoundError:
            continue
        records.append({
            "key": f"megadepth:{i:06d}",
            "image0": str(img0), "image1": str(img1),
            "K0": np.asarray(pair["K0"], dtype=np.float64),
            "K1": np.asarray(pair["K1"], dtype=np.float64),
            "size0_hw": pair.get("size0_hw"), "size1_hw": pair.get("size1_hw"),
        })
    return records


def split_pair_records(records, source, seed, weights):
    order = list(records)
    random.Random(seed + 100 + sum(ord(c) for c in source)).shuffle(order)
    n = len(order)
    a = int(round(n * weights[0]))
    b = int(round(n * weights[1]))
    c = n - a - b
    return {
        "train": order[:a],
        "val": order[a:a + b],
        "test": order[a + b:],
    }


def allocate_quota(available, mix, total_target):
    raw = {s: total_target * mix.get(s, 0.0) for s in available}
    quota = {s: min(int(raw[s]), available[s]) for s in available}
    remaining = int(total_target - sum(quota.values()))
    order = sorted(available, key=lambda s: raw[s] - quota[s], reverse=True)
    while remaining > 0 and any(quota[s] < available[s] for s in order):
        progressed = False
        for s in order:
            if remaining <= 0:
                break
            if quota[s] < available[s]:
                quota[s] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quota


def collect_pose_source(records, source, split_name, xfeat, helper, mf, args, device):
    rng = np.random.default_rng(args.seed + {"train": 0, "val": 1, "test": 2}[split_name])
    xs, ys, keys = [], [], []
    for rec in records:
        img0 = cv2.imread(rec["image0"], cv2.IMREAD_COLOR)
        img1 = cv2.imread(rec["image1"], cv2.IMREAD_COLOR)
        if img0 is None or img1 is None:
            continue
        if rec.get("size0_hw"):
            h0, w0 = rec["size0_hw"]
            img0 = cv2.resize(img0, (int(w0), int(h0)))
        if rec.get("size1_hw"):
            h1, w1 = rec["size1_hw"]
            img1 = cv2.resize(img1, (int(w1), int(h1)))
        result = extract_pair_features_pose(
            xfeat, helper, mf, img0, img1, rec["K0"], rec["K1"], args, rng
        )
        if result is not None:
            xs.append(result[0])
            ys.append(result[1])
            keys.append(rec["key"])
    if not xs:
        return np.empty((0, len(helper.feature_cols)), dtype=np.float32), np.empty((0,), dtype=np.float32), []
    print(f"[{source}/{split_name}] pairs={len(records)} usable={len(keys)} rows={sum(len(y) for y in ys)}")
    return np.concatenate(xs), np.concatenate(ys), keys


def build_multi_features(args, device, xfeat_cls, mf_module, columns):
    mix = parse_source_mix(args.source_mix)
    split_total = float(args.train_seq + args.val_seq + args.test_seq)
    split_weights = (args.train_seq / split_total, args.val_seq / split_total, args.test_seq / split_total)

    hp_z = np.load(args.hpatches_features)
    hp_manifest = json.loads(Path(args.hpatches_features).with_name("features_manifest.json").read_text())
    hp_pair_ids = {
        name: [f"hpatches:{s}" for s in hp_manifest["splits"][name]]
        for name in ("train", "val", "test")
    }

    pose_sources = {}
    if "scannet1500" in mix:
        pose_sources["scannet1500"] = split_pair_records(load_scannet_pairs(args), "scannet1500", args.seed, split_weights)
    if "megadepth1500" in mix:
        pose_sources["megadepth1500"] = split_pair_records(load_megadepth_pairs(args), "megadepth1500", args.seed, split_weights)

    xfeat = build_frozen_xfeat(xfeat_cls, device, args.top_k)
    helper = pair_feature_helper(mf_module, columns)
    result = {}
    pair_ids = {}
    source_counts = {}
    for name in ("train", "val", "test"):
        available = {"hpatches": 5 * len(hp_pair_ids[name])}
        for src, splits in pose_sources.items():
            available[src] = len(splits[name])
        total_target = args.max_pairs_per_split if args.max_pairs_per_split > 0 else sum(available.values())
        quota = allocate_quota(available, mix, total_target)
        source_counts[name] = quota
        print(f"[{name}] available={available} quota={quota}")

        X_hp = hp_z[f"X_{name}"]
        y_hp = hp_z[f"y_{name}"]
        keep_hp = int(round(len(y_hp) * quota["hpatches"] / max(available["hpatches"], 1)))
        if keep_hp < len(y_hp):
            hp_rng = np.random.default_rng(args.seed + {"train": 0, "val": 1, "test": 2}[name] + 7)
            hp_idx = np.sort(hp_rng.choice(len(y_hp), keep_hp, replace=False))
            X_hp, y_hp = X_hp[hp_idx], y_hp[hp_idx]
        X_parts, y_parts, ids = [], [], []
        if len(y_hp):
            X_parts.append(X_hp)
            y_parts.append(y_hp)
            ids.extend(hp_pair_ids[name][:max(1, int(np.ceil(quota["hpatches"] / 5)))])
        for src, splits in pose_sources.items():
            recs = splits[name][:quota[src]]
            Xs, ys, keys = collect_pose_source(recs, src, name, xfeat, helper, mf_module, args, device)
            if len(Xs):
                X_parts.append(Xs)
                y_parts.append(ys)
                ids.extend(keys)
        result[name] = (np.concatenate(X_parts), np.concatenate(y_parts))
        pair_ids[name] = ids

    out_npz = Path(args.out_dir) / "features.npz"
    np.savez(
        out_npz,
        X_train=result["train"][0], y_train=result["train"][1],
        X_val=result["val"][0], y_val=result["val"][1],
        X_test=result["test"][0], y_test=result["test"][1],
        feature_cols=np.array(columns),
    )
    saved_args = {k: v for k, v in vars(args).items() if "seed" not in k}
    saved_args["source_counts"] = source_counts
    saved_args["source_mix_effective_by_pairs"] = {
        name: {s: source_counts[name].get(s, 0) / max(sum(source_counts[name].values()), 1) for s in source_counts[name]}
        for name in ("train", "val", "test")
    }
    manifest = {
        "feature_cols": list(columns),
        "n_features": len(columns),
        "splits": pair_ids,
        "shapes": {name: result[name][0].shape for name in ("train", "val", "test")},
        "pos_ratios": {name: float(result[name][1].mean()) for name in ("train", "val", "test")},
        "args": saved_args,
    }
    manifest_path = Path(args.out_dir) / "features_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("saved features:", out_npz)
    print("saved manifest:", manifest_path)
    return manifest


def load_manifest_features(args):
    npz_path = Path(args.features_npz)
    manifest_path = Path(args.manifest)
    z = np.load(npz_path)
    manifest = json.loads(manifest_path.read_text())
    columns = [str(c) for c in z["feature_cols"]]
    arrays = {name: (z[f"X_{name}"], z[f"y_{name}"]) for name in ("train", "val", "test")}
    if args.feature_order_seed is not None:
        order = np.random.default_rng(args.feature_order_seed).permutation(len(columns))
        columns = [columns[i] for i in order]
        arrays = {name: (np.ascontiguousarray(x[:, order]), y) for name, (x, y) in arrays.items()}
    return columns, arrays, manifest


def eval_model(model, X, y, device, amp, batch=200_000):
    model.eval()
    probs = []
    xt = torch.from_numpy(X)
    with torch.no_grad():
        for st in range(0, len(xt), batch):
            xb = xt[st:st + batch].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                p = torch.sigmoid(model(xb))
            probs.append(p.float().detach().cpu().numpy())
    prob = np.concatenate(probs)
    out = {"ap": float(average_precision_score(y, prob))}
    try:
        out["roc_auc"] = float(roc_auc_score(y, prob))
    except Exception:
        out["roc_auc"] = None
    return out, prob


def train_model(Xtr, ytr, Xval, yval, args, device, out_dir, columns, cache_test=None):
    sk_scaler = StandardScaler().fit(Xtr)
    Xtr_s = sk_scaler.transform(Xtr).astype(np.float32)
    Xval_s = sk_scaler.transform(Xval).astype(np.float32)

    pos = float(ytr.sum())
    neg = float(len(ytr) - pos)
    pos_weight = float(neg / max(pos, 1.0))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    conv_config = None
    if args.model_type in ("conv1d", "residual_dense"):
        conv_config = {
            "channels": [args.conv_c1, args.conv_c2],
            "kernel_size": args.conv_kernel,
            "pool": args.conv_pool,
            "interaction": args.conv_interaction,
            "residual": bool(args.conv_residual),
            "multi_scale": bool(args.conv_multi_scale),
            "use_skip": not args.conv_no_skip,
        }
        if args.model_type == "residual_dense":
            conv_config["dense_rank"] = getattr(args, "dense_rank", 11)
        model = mf.Conv1DMFilterHead(
            input_dim=len(columns), hidden_dim=64, dropout=args.dropout, **conv_config
        ).to(device)
    else:
        model = mf.MLPBinaryHeadCompat(input_dim=len(columns), hidden_dim=64, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] type={args.model_type} trainable_params={n_params} conv_config={conv_config}")
    dataset_cls = BatchedTensorDataset if args.vectorized_batches else TensorDataset
    ds = dataset_cls(torch.from_numpy(Xtr_s), torch.from_numpy(ytr))
    dl = DataLoader(
        ds,
        collate_fn=_collated_batch if args.vectorized_batches else None,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = args.amp and device.type == "cuda"
    grad_scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_ap = -1.0
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
            losses.append(float(loss.detach().cpu()))
        metrics, _ = eval_model(model, Xval_s, yval, device, use_amp)
        metrics.update(epoch=epoch, loss=float(np.mean(losses)))
        history.append(metrics)
        print(f"epoch {epoch}: " + json.dumps(metrics, ensure_ascii=False))
        if metrics["ap"] > best_ap:
            best_ap = metrics["ap"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ckpt = {
        "feature_cols": list(columns),
        "input_dim": len(columns),
        "hidden_dim": 64,
        "dropout": args.dropout,
        "model_type": args.model_type,
        "conv_config": conv_config,
        "model_state_dict": best_state,
    }
    ckpt_path = out_dir / "m_head.pt"
    scaler_path = out_dir / "scaler.joblib"
    torch.save(ckpt, ckpt_path)
    joblib.dump(sk_scaler, scaler_path)

    final_metrics, _ = eval_model(model, Xval_s, yval, device, use_amp)
    summary = {
        "train_rows": int(len(ytr)),
        "n_params": int(n_params),
        "model_type": args.model_type,
        "conv_config": conv_config,
        "train_pos_ratio": float(ytr.mean()),
        "val_rows": int(len(yval)),
        "val_pos_ratio": float(yval.mean()),
        "pos_weight": pos_weight,
        "best_ap": float(best_ap),
        "best_epoch": int(max(history, key=lambda row: row["ap"])["epoch"]),
        "feature_cols": list(columns),
        "final_val": final_metrics,
        "history": history,
        "ckpt": str(ckpt_path),
        "scaler": str(scaler_path),
        "device": str(device),
        "args": {k: v for k, v in vars(args).items() if "seed" not in k},
    }
    if cache_test is not None:
        Xte, yte = cache_test
        Xte_s = sk_scaler.transform(Xte).astype(np.float32)
        test_metrics, _ = eval_model(model, Xte_s, yte, device, use_amp)
        summary["cache_test"] = {"rows": int(len(yte)), **test_metrics}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return ckpt_path, scaler_path, summary


def verify_inference(pkg, ckpt_path, scaler_path, hpatches_root, top_k, device):
    infer = mf.XFeatMFilter(
        m_model_path=str(ckpt_path),
        m_scaler_path=str(scaler_path),
        top_k=top_k,
        retain_ratio=0.90,
        device=str(device),
    )
    seqs = sorted(p for p in hpatches_root.iterdir() if p.is_dir() and (p.name.startswith("i_") or p.name.startswith("v_")))
    img0 = cv2.imread(str(seqs[-1] / "1.ppm"), cv2.IMREAD_COLOR)
    img1 = cv2.imread(str(seqs[-1] / "2.ppm"), cv2.IMREAD_COLOR)
    p0, p1 = infer.match_xfeat_mfilter(img0, img1, top_k=top_k)
    print(f"[verify] inference loaded ok, matches={len(p0)}, shape0={p0.shape}, shape1={p1.shape}")


def profile(device, args, xfeat_cls, img_h, img_w):
    print("===== XFeat detectAndCompute (batched images) =====")
    xfeat = build_frozen_xfeat(xfeat_cls, device, args.top_k)
    rows = []
    for bs in (1, 2, 4, 8, 16):
        images = torch.randint(0, 255, (bs, 3, img_h, img_w), dtype=torch.uint8)
        for _ in range(2):
            xfeat.detectAndCompute(images, top_k=args.top_k)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(5):
            xfeat.detectAndCompute(images, top_k=args.top_k)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
        rows.append({"batch": bs, "ms_per_batch": round(ms, 2), "ms_per_image": round(ms / bs, 2), "peak_mb": round(peak, 1)})
        print(json.dumps(rows[-1]))

    print("===== MLP train step (forward+backward+step) =====")
    use_amp = args.amp and device.type == "cuda"
    model = mf.MLPBinaryHeadCompat(31, 64, args.dropout).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    step_rows = []
    for bs in (1024, 4096, 8192, 16384, 32768, 65536, 131072):
        x = torch.randn(bs, 31, device=device)
        y = (torch.rand(bs, device=device) > 0.95).float()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(10):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
        step_rows.append({"batch": bs, "ms_per_step": round(ms, 3), "peak_mb": round(peak, 1)})
        print(json.dumps(step_rows[-1]))
    return {"xfeat": rows, "mlp_train_step": step_rows}


if __name__ == "__main__":
    args = parse_args()
    pkg, _ = setup_imports(args.package_root)
    from modules import xfeat as xfeat_module
    from modules import xfeat_mfilter as mf
    from modules.xfeat_mselect import FEATURE_COLS_FULL

    if (args.feature_order_seed is not None or args.report_cache_test) and args.mode != "train-manifest":
        raise ValueError("Feature permutation and cached test metrics require train-manifest mode")
    if args.conv_no_skip and (args.model_type != "conv1d" or not args.conv_residual):
        raise ValueError("--conv-no-skip requires --model-type conv1d --conv-residual")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}, torch={torch.__version__}, cuda_build={torch.version.cuda}")

    if args.mode == "train-manifest":
        if not args.features_npz or not args.manifest:
            raise ValueError("train-manifest requires --features-npz and --manifest")
        columns, arrays, manifest = load_manifest_features(args)
        print("loaded manifest:", args.manifest)
        print("splits:", {k: manifest["shapes"][k] for k in ("train", "val", "test")})
        print("pos_ratios:", manifest["pos_ratios"])
        ckpt_path, scaler_path, summary = train_model(
            arrays["train"][0], arrays["train"][1],
            arrays["val"][0], arrays["val"][1],
            args, device, out_dir, columns,
            cache_test=arrays["test"] if args.report_cache_test else None,
        )
        if not args.skip_inference_check:
            verify_inference(pkg, ckpt_path, scaler_path, Path(args.hpatches_root), args.top_k, device)
        print("===== done =====")
        print("saved:", ckpt_path, scaler_path, out_dir / "train_summary.json")
        sys.exit(0)

    rng = random.Random(args.seed)
    all_seqs = sorted(
        p for p in Path(args.hpatches_root).iterdir()
        if p.is_dir() and (p.name.startswith("i_") or p.name.startswith("v_"))
    )
    rng.shuffle(all_seqs)
    n_train, n_val, n_test = args.train_seq, args.val_seq, args.test_seq
    if n_train + n_val + n_test > len(all_seqs):
        raise ValueError(f"Requested {n_train}+{n_val}+{n_test} sequences but only {len(all_seqs)} available")
    train_seqs = all_seqs[:n_train]
    val_seqs = all_seqs[n_train:n_train + n_val]
    test_seqs = all_seqs[n_train + n_val:n_train + n_val + n_test]
    print(f"split: train={len(train_seqs)} val={len(val_seqs)} test={len(test_seqs)}")

    if args.mode == "profile":
        sample = cv2.imread(str(all_seqs[0] / "1.ppm"), cv2.IMREAD_COLOR)
        h, w = sample.shape[:2]
        result = profile(device, args, xfeat_module.XFeat, h, w)
        (out_dir / "profile.json").write_text(json.dumps(result, indent=2))
        print("saved", out_dir / "profile.json")
        sys.exit(0)

    if args.mode == "build-multi":
        manifest = build_multi_features(args, device, xfeat_module.XFeat, mf, FEATURE_COLS_FULL)
        print("build-multi done:", {k: v for k, v in manifest["shapes"].items()})
        sys.exit(0)

    xfeat = build_frozen_xfeat(xfeat_module.XFeat, device, args.top_k)
    helper = pair_feature_helper(mf, FEATURE_COLS_FULL)
    columns = helper.feature_cols

    Xtr, ytr = collect_split(train_seqs, "train", Path(args.hpatches_root), xfeat, helper, mf, args, device)
    Xval, yval = collect_split(val_seqs, "val", Path(args.hpatches_root), xfeat, helper, mf, args, device)
    Xte, yte = collect_split(test_seqs, "test", Path(args.hpatches_root), xfeat, helper, mf, args, device)
    np.savez(
        out_dir / "features.npz",
        X_train=Xtr, y_train=ytr,
        X_val=Xval, y_val=yval,
        X_test=Xte, y_test=yte,
        feature_cols=np.array(columns),
    )
    manifest = {
        "feature_cols": list(columns),
        "n_features": len(columns),
        "splits": {
            "train": [p.name for p in train_seqs],
            "val": [p.name for p in val_seqs],
            "test": [p.name for p in test_seqs],
        },
        "shapes": {"train": Xtr.shape, "val": Xval.shape, "test": Xte.shape},
        "pos_ratios": {"train": float(ytr.mean()), "val": float(yval.mean()), "test": float(yte.mean())},
        "args": {k: v for k, v in vars(args).items() if "seed" not in k},
    }
    (out_dir / "features_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("saved features:", out_dir / "features.npz")
    print("saved manifest:", out_dir / "features_manifest.json")
    if args.mode == "features":
        sys.exit(0)

    ckpt_path, scaler_path, summary = train_model(Xtr, ytr, Xval, yval, args, device, out_dir, columns)
    if not args.skip_inference_check:
        verify_inference(pkg, ckpt_path, scaler_path, Path(args.hpatches_root), args.top_k, device)
    print("===== done =====")
    print("saved:", ckpt_path, scaler_path, out_dir / "train_summary.json")
