import argparse
import os
import zlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


def as_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def to_torch_idx(x, device):
    if torch.is_tensor(x):
        return x.to(device=device, dtype=torch.long)
    return torch.as_tensor(x, device=device, dtype=torch.long)


def error_auc(errors, thresholds=(3, 5, 10)):
    errors = np.array(errors, dtype=np.float64)
    errors = np.nan_to_num(errors, nan=np.inf, posinf=np.inf, neginf=np.inf)
    errors = np.sort(errors)

    n = len(errors)
    if n == 0:
        return {f"H-AUC@{t}": 0.0 for t in thresholds}

    recall = np.arange(1, n + 1) / n
    errors_ext = np.r_[0.0, errors]
    recall_ext = np.r_[0.0, recall]

    out = {}
    for thr in thresholds:
        last = np.searchsorted(errors_ext, thr, side="right")
        if last == 0:
            auc = 0.0
        else:
            x = np.r_[errors_ext[:last], thr]
            y_last = recall_ext[last - 1]
            y = np.r_[recall_ext[:last], y_last]
            auc = (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(y, x) / thr
        out[f"H-AUC@{thr}"] = float(auc * 100.0)
    return out


def load_image(path):
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def corner_error(H_est, H_gt, w, h):
    if H_est is None:
        return float("inf")

    corners = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)

    pred = cv2.perspectiveTransform(corners, H_est).reshape(-1, 2)
    gt = cv2.perspectiveTransform(corners, H_gt).reshape(-1, 2)

    return float(np.mean(np.linalg.norm(pred - gt, axis=1)))


def match_error_mma(mkpts0, mkpts1, H_gt, thr=3.0):
    if len(mkpts0) == 0:
        return 0.0

    pts0 = np.asarray(mkpts0, dtype=np.float32).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(pts0, H_gt).reshape(-1, 2)
    pts1 = np.asarray(mkpts1, dtype=np.float32)

    err = np.linalg.norm(proj - pts1, axis=1)
    return float(np.mean(err < thr) * 100.0)


@torch.inference_mode()
def match_xfeat_raw(model, img0, img1, top_k=4096):
    mkpts0, mkpts1 = model.match_xfeat(img0, img1, top_k=top_k)
    return as_np(mkpts0).astype(np.float32), as_np(mkpts1).astype(np.float32)


@torch.inference_mode()
def match_xfeat_simfilter(model, img0, img1, top_k=4096, retain_ratio=0.90, min_keep=100):
    img0_t = model.parse_input(img0)
    img1_t = model.parse_input(img1)

    out0 = model.detectAndCompute(img0_t, top_k=top_k)[0]
    out1 = model.detectAndCompute(img1_t, top_k=top_k)[0]

    desc0 = out0["descriptors"]
    desc1 = out1["descriptors"]

    idx0, idx1 = model.match(desc0, desc1, min_cossim=-1)

    idx0 = to_torch_idx(idx0, desc0.device)
    idx1 = to_torch_idx(idx1, desc1.device)

    n = int(idx0.numel())
    if n == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    if retain_ratio >= 0.999:
        keep = torch.arange(n, device=idx0.device)
    else:
        sim = torch.sum(desc0[idx0] * desc1[idx1], dim=1)
        keep_n = int(np.ceil(retain_ratio * n))
        keep_n = min(n, max(min_keep, keep_n))
        keep = torch.argsort(sim, descending=True)[:keep_n]

    k0 = out0["keypoints"][idx0[keep]]
    k1 = out1["keypoints"][idx1[keep]]

    return as_np(k0).astype(np.float32), as_np(k1).astype(np.float32)


def build_matcher(args):
    sys.path.insert(0, str(Path(args.project) / "accelerated_features"))

    if args.method in ["xfeat", "xfeat-sim"]:
        from modules.xfeat import XFeat
        model = XFeat(top_k=args.source_top_k)
        if args.method == "xfeat":
            return lambda img0, img1: match_xfeat_raw(model, img0, img1, top_k=args.source_top_k)
        return lambda img0, img1: match_xfeat_simfilter(
            model,
            img0,
            img1,
            top_k=args.source_top_k,
            retain_ratio=args.retain_ratio,
            min_keep=args.min_keep,
        )

    if args.method == "mfilter":
        from modules.xfeat_mfilter import XFeatMFilter
        model = XFeatMFilter(
            m_model_path=args.m_model_path,
            m_scaler_path=args.m_scaler_path,
            top_k=args.source_top_k,
            retain_ratio=args.retain_ratio,
            min_keep=args.min_keep,
            device=args.device,
        )
        return model.match_xfeat_mfilter

    raise ValueError(args.method)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument("--method", type=str, choices=["xfeat", "xfeat-sim", "mfilter"], required=True)
    parser.add_argument("--source-top-k", type=int, default=4096)
    parser.add_argument("--retain-ratio", type=float, default=0.90)
    parser.add_argument("--min-keep", type=int, default=100)
    parser.add_argument("--ransac-thr", type=float, default=3.0)
    parser.add_argument("--max-seq", type=int, default=-1)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument(
        "--m-model-path",
        type=str,
        default="weights/m_head_pairaware.pt",
    )
    parser.add_argument(
        "--m-scaler-path",
        type=str,
        default="weights/scaler.joblib",
    )

    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seqs = sorted([p for p in dataset_root.iterdir() if p.is_dir() and (p.name.startswith("i_") or p.name.startswith("v_"))])
    if args.max_seq > 0:
        seqs = seqs[: args.max_seq]

    print(f"[HPatches] dataset_root={dataset_root}")
    print(f"[HPatches] num_sequences={len(seqs)}")
    print(f"[HPatches] method={args.method}, retain={args.retain_ratio}, ransac_thr={args.ransac_thr}")

    matcher = build_matcher(args)

    rows = []
    pair_id = 0
    total_match_time = 0.0

    for si, seq in enumerate(seqs):
        img1_path = seq / "1.ppm"
        if not img1_path.exists():
            print("[skip] missing 1.ppm:", seq)
            continue

        img0 = load_image(img1_path)
        h0, w0 = img0.shape[:2]

        for j in range(2, 7):
            imgj_path = seq / f"{j}.ppm"
            H_path = seq / f"H_1_{j}"

            if not imgj_path.exists() or not H_path.exists():
                continue

            img1 = load_image(imgj_path)
            H_gt = np.loadtxt(str(H_path)).astype(np.float64)

            t0 = time.perf_counter()
            try:
                mkpts0, mkpts1 = matcher(img0, img1)
            except Exception as e:
                raise RuntimeError(f"{seq.name} 1-{j}: match failed") from e
                mkpts0 = np.empty((0, 2), dtype=np.float32)
                mkpts1 = np.empty((0, 2), dtype=np.float32)
            t1 = time.perf_counter()

            match_ms = (t1 - t0) * 1000.0
            total_match_time += match_ms

            n_matches = len(mkpts0)
            if n_matches >= 4:
                cv2.setRNGSeed((int(os.environ.get("MFILTER_GEOMETRY_KEY", zlib.crc32(b"hpatches"))) + int(pair_id)) % (2**31-1))
                H_est, mask = cv2.findHomography(
                    mkpts0,
                    mkpts1,
                    cv2.RANSAC,
                    args.ransac_thr,
                    maxIters=10000,
                    confidence=0.999,
                )
                if mask is None:
                    inliers = 0
                else:
                    inliers = int(mask.ravel().astype(bool).sum())
            else:
                H_est = None
                inliers = 0

            err = corner_error(H_est, H_gt, w0, h0)
            mma3 = match_error_mma(mkpts0, mkpts1, H_gt, thr=3.0)

            rows.append({
                "pair_id": pair_id,
                "seq": seq.name,
                "pair": f"1-{j}",
                "type": seq.name[0],
                "num_matches": n_matches,
                "num_inliers": inliers,
                "inlier_ratio": inliers / n_matches if n_matches > 0 else 0.0,
                "corner_error": err,
                "mma3": mma3,
                "match_time_ms": match_ms,
            })
            pair_id += 1

        if (si + 1) % 10 == 0:
            print(f"[progress] {si+1}/{len(seqs)} sequences")

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise RuntimeError("No HPatches pairs evaluated. Check dataset root.")

    aucs = error_auc(df["corner_error"].values, thresholds=(3, 5, 10))

    summary = {
        "method": args.method,
        "retain_ratio": float(args.retain_ratio),
        "source_top_k": int(args.source_top_k),
        "ransac_thr": float(args.ransac_thr),
        "num_sequences": int(len(seqs)),
        "num_pairs": int(len(df)),
        "H-AUC@3": aucs["H-AUC@3"],
        "H-AUC@5": aucs["H-AUC@5"],
        "H-AUC@10": aucs["H-AUC@10"],
        "MMA@3": float(df["mma3"].mean()),
        "avg_matches": float(df["num_matches"].mean()),
        "avg_inliers": float(df["num_inliers"].mean()),
        "inlier_ratio": float(df["num_inliers"].sum() / max(df["num_matches"].sum(), 1)),
        "avg_match_time_ms": float(df["match_time_ms"].mean()),
        "per_pair_csv": str(out_dir / f"hpatches_{args.method}_per_pair.csv"),
    }

    per_pair_path = out_dir / f"hpatches_{args.method}_per_pair.csv"
    summary_json = out_dir / f"hpatches_{args.method}_summary.json"
    summary_csv = out_dir / f"hpatches_{args.method}_summary.csv"

    df.to_csv(per_pair_path, index=False)
    Path(summary_json).write_text(json.dumps(summary, indent=2))
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)

    print("\n===== HPatches summary =====")
    print(pd.DataFrame([summary]).T)
    print("saved per-pair:", per_pair_path)
    print("saved summary:", summary_json)
    print("saved summary csv:", summary_csv)


if __name__ == "__main__":
    main()
