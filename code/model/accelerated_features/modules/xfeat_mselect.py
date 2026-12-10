import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn

from modules.xfeat import XFeat


FEATURE_COLS_FULL = [
    "rank",
    "rank_norm",
    "score",
    "score_z",
    "score_over_mean",
    "x_norm",
    "y_norm",
    "center_distance",
    "desc_l2_norm",
    "grid_keypoint_count_norm",
    "grid_score_mean",
    "grid_score_max",
    "grid_score_std",
    "score_over_grid_mean",
    "score_over_grid_max",
    "score_percentile_global",
    "score_percentile_grid",
    "image_grid_occupancy",
    "image_grid_entropy",
    "image_score_entropy",
    "best_sim",
    "second_sim",
    "sim_margin",
    "sim_ratio",
    "is_mutual_nn",
    "matched_rank_other",
    "matched_rank_norm_other",
    "matched_score_other",
    "matched_x_norm_other",
    "matched_y_norm_other",
    "matched_center_distance_other",
]


class MLPBinaryHeadCompat(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _entropy_from_probs(p):
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    if len(p) == 0:
        return 0.0
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p) + 1e-12))


def _rank_percentile_desc(values):
    values = np.asarray(values)
    order = np.argsort(-values)
    pct = np.empty_like(values, dtype=np.float32)
    if len(values) <= 1:
        pct[:] = 1.0
    else:
        pct[order] = 1.0 - np.arange(len(values), dtype=np.float32) / float(len(values) - 1)
    return pct


def _basic_features(kpts_np, scores_np, desc_np, img_shape, grid_size=8):
    h, w = img_shape[:2]
    n = len(kpts_np)

    x = kpts_np[:, 0].astype(np.float32)
    y = kpts_np[:, 1].astype(np.float32)

    x_norm = np.clip(x / max(w - 1, 1), 0, 1)
    y_norm = np.clip(y / max(h - 1, 1), 0, 1)

    center_distance = np.sqrt((x_norm - 0.5) ** 2 + (y_norm - 0.5) ** 2).astype(np.float32)

    rank = np.arange(n, dtype=np.float32)
    rank_norm = rank / max(n - 1, 1)

    scores = scores_np.astype(np.float32)
    score_mean = float(scores.mean()) if n > 0 else 0.0
    score_std = float(scores.std()) if n > 0 else 0.0

    score_z = (scores - score_mean) / (score_std + 1e-6)
    score_over_mean = scores / (score_mean + 1e-6)

    desc_l2_norm = np.linalg.norm(desc_np.astype(np.float32), axis=1)

    gx = np.clip((x_norm * grid_size).astype(np.int64), 0, grid_size - 1)
    gy = np.clip((y_norm * grid_size).astype(np.int64), 0, grid_size - 1)
    cell = gy * grid_size + gx
    num_cells = grid_size * grid_size

    counts = np.bincount(cell, minlength=num_cells).astype(np.float32)
    image_grid_occupancy = float((counts > 0).mean())

    count_prob = counts / max(counts.sum(), 1.0)
    image_grid_entropy = _entropy_from_probs(count_prob[count_prob > 0])

    score_pos = scores - scores.min() + 1e-6
    score_prob = score_pos / max(score_pos.sum(), 1e-6)
    image_score_entropy = _entropy_from_probs(score_prob)

    grid_count_norm = counts[cell] / max(n, 1)

    grid_score_mean_arr = np.zeros(num_cells, dtype=np.float32)
    grid_score_max_arr = np.zeros(num_cells, dtype=np.float32)
    grid_score_std_arr = np.zeros(num_cells, dtype=np.float32)

    score_percentile_grid = np.zeros(n, dtype=np.float32)

    for c in range(num_cells):
        idx = np.where(cell == c)[0]
        if len(idx) == 0:
            continue
        s = scores[idx]
        grid_score_mean_arr[c] = s.mean()
        grid_score_max_arr[c] = s.max()
        grid_score_std_arr[c] = s.std()

        local_order = idx[np.argsort(-s)]
        if len(idx) <= 1:
            score_percentile_grid[idx] = 1.0
        else:
            vals = 1.0 - np.arange(len(idx), dtype=np.float32) / float(len(idx) - 1)
            score_percentile_grid[local_order] = vals

    grid_score_mean = grid_score_mean_arr[cell]
    grid_score_max = grid_score_max_arr[cell]
    grid_score_std = grid_score_std_arr[cell]

    score_over_grid_mean = scores / (grid_score_mean + 1e-6)
    score_over_grid_max = scores / (grid_score_max + 1e-6)

    score_percentile_global = _rank_percentile_desc(scores)

    return {
        "rank": rank,
        "rank_norm": rank_norm,
        "score": scores,
        "score_z": score_z.astype(np.float32),
        "score_over_mean": score_over_mean.astype(np.float32),
        "x_norm": x_norm.astype(np.float32),
        "y_norm": y_norm.astype(np.float32),
        "center_distance": center_distance.astype(np.float32),
        "desc_l2_norm": desc_l2_norm.astype(np.float32),
        "grid_keypoint_count_norm": grid_count_norm.astype(np.float32),
        "grid_score_mean": grid_score_mean.astype(np.float32),
        "grid_score_max": grid_score_max.astype(np.float32),
        "grid_score_std": grid_score_std.astype(np.float32),
        "score_over_grid_mean": score_over_grid_mean.astype(np.float32),
        "score_over_grid_max": score_over_grid_max.astype(np.float32),
        "score_percentile_global": score_percentile_global.astype(np.float32),
        "score_percentile_grid": score_percentile_grid.astype(np.float32),
        "image_grid_occupancy": np.full(n, image_grid_occupancy, dtype=np.float32),
        "image_grid_entropy": np.full(n, image_grid_entropy, dtype=np.float32),
        "image_score_entropy": np.full(n, image_score_entropy, dtype=np.float32),
    }


class XFeatMSelect(XFeat):
    def __init__(
        self,
        m_model_path,
        m_scaler_path,
        weights=None,
        top_k=4096,
        final_k=3500,
        candidate_c=3600,
        mode="s_then_m",
        grid_size=8,
        device="cuda",
    ):
        if weights is None:
            super().__init__(top_k=top_k)
        else:
            super().__init__(weights=weights, top_k=top_k)

        self.source_top_k = top_k
        self.final_k = final_k
        self.candidate_c = candidate_c
        self.mode = mode
        self.grid_size = grid_size

        self.m_device = torch.device(device if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(m_model_path, map_location=self.m_device)
        self.feature_cols = ckpt["feature_cols"]
        input_dim = ckpt.get("input_dim", ckpt.get("in_dim", len(self.feature_cols)))
        hidden_dim = ckpt.get("hidden_dim", 64)
        dropout = ckpt.get("dropout", 0.10)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt.get("model")))

        self.m_model = MLPBinaryHeadCompat(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(self.m_device)
        self.m_model.load_state_dict(state)
        self.m_model.eval()

        self.scaler = joblib.load(m_scaler_path)

        print(
            f"[XFeatMSelect] mode={self.mode}, source_top_k={self.source_top_k}, "
            f"candidate_c={self.candidate_c}, final_k={self.final_k}, input_dim={input_dim}"
        )

    def _pair_features_one_side(
        self,
        basic_a,
        basic_b,
        desc_a_t,
        desc_b_t,
        sim_t,
        side_name="0",
    ):
        n_a = sim_t.shape[0]
        n_b = sim_t.shape[1]

        if n_a == 0 or n_b == 0:
            raise RuntimeError("Empty descriptors in M-select feature construction.")

        k2 = min(2, n_b)
        topv, topi = torch.topk(sim_t, k=k2, dim=1)
        best_sim = topv[:, 0].detach().cpu().numpy().astype(np.float32)
        best_idx = topi[:, 0].detach().cpu().numpy().astype(np.int64)

        if k2 == 2:
            second_sim = topv[:, 1].detach().cpu().numpy().astype(np.float32)
        else:
            second_sim = np.zeros_like(best_sim)

        match_ab = torch.argmax(sim_t, dim=1)
        match_ba = torch.argmax(sim_t.t(), dim=1)
        idx_a = torch.arange(n_a, device=sim_t.device)
        is_mnn = (match_ba[match_ab] == idx_a).detach().cpu().numpy().astype(np.float32)

        rows = {}
        rows.update(basic_a)

        rows["best_sim"] = best_sim
        rows["second_sim"] = second_sim
        rows["sim_margin"] = (best_sim - second_sim).astype(np.float32)
        rows["sim_ratio"] = (best_sim / (second_sim + 1e-6)).astype(np.float32)
        rows["is_mutual_nn"] = is_mnn

        rows["matched_rank_other"] = basic_b["rank"][best_idx].astype(np.float32)
        rows["matched_rank_norm_other"] = basic_b["rank_norm"][best_idx].astype(np.float32)
        rows["matched_score_other"] = basic_b["score"][best_idx].astype(np.float32)
        rows["matched_x_norm_other"] = basic_b["x_norm"][best_idx].astype(np.float32)
        rows["matched_y_norm_other"] = basic_b["y_norm"][best_idx].astype(np.float32)
        rows["matched_center_distance_other"] = basic_b["center_distance"][best_idx].astype(np.float32)

        df = pd.DataFrame({c: rows[c] for c in self.feature_cols})
        return df

    @torch.no_grad()
    def _predict_m_scores(self, out0, out1, img0_shape, img1_shape):
        k0 = out0["keypoints"].detach().cpu().numpy()
        k1 = out1["keypoints"].detach().cpu().numpy()
        s0 = out0["scores"].detach().cpu().numpy()
        s1 = out1["scores"].detach().cpu().numpy()
        d0_np = out0["descriptors"].detach().cpu().numpy()
        d1_np = out1["descriptors"].detach().cpu().numpy()

        basic0 = _basic_features(k0, s0, d0_np, img0_shape, grid_size=self.grid_size)
        basic1 = _basic_features(k1, s1, d1_np, img1_shape, grid_size=self.grid_size)

        d0 = out0["descriptors"]
        d1 = out1["descriptors"]
        sim01 = d0 @ d1.t()

        X0_df = self._pair_features_one_side(basic0, basic1, d0, d1, sim01, side_name="0")
        X1_df = self._pair_features_one_side(basic1, basic0, d1, d0, sim01.t(), side_name="1")

        X0 = self.scaler.transform(X0_df.values).astype("float32")
        X1 = self.scaler.transform(X1_df.values).astype("float32")

        def infer(X):
            outs = []
            bs = 65536
            for st in range(0, len(X), bs):
                xb = torch.from_numpy(X[st:st + bs]).to(self.m_device)
                prob = torch.sigmoid(self.m_model(xb)).detach().cpu().numpy()
                outs.append(prob)
            return np.concatenate(outs, axis=0)

        return infer(X0), infer(X1)

    def _select_indices(self, m_scores, xfeat_scores):
        n = len(m_scores)
        final_k = min(self.final_k, n)

        if self.mode == "m_only":
            return np.argsort(-m_scores)[:final_k]

        if self.mode == "s_then_m":
            c = min(self.candidate_c, n)
            cand = np.argsort(-xfeat_scores)[:c]
            cand_sorted = cand[np.argsort(-m_scores[cand])]
            return cand_sorted[:final_k]

        raise ValueError(f"Unknown mode: {self.mode}")

    @torch.inference_mode()
    def match_xfeat_mselect(self, img1, img2, top_k=None, min_cossim=-1):
        if top_k is None:
            top_k = self.source_top_k

        img1_np = img1
        img2_np = img2

        img1_t = self.parse_input(img1)
        img2_t = self.parse_input(img2)

        out1 = self.detectAndCompute(img1_t, top_k=top_k)[0]
        out2 = self.detectAndCompute(img2_t, top_k=top_k)[0]

        m0, m1 = self._predict_m_scores(out1, out2, img1_np.shape, img2_np.shape)

        scores0 = out1["scores"].detach().cpu().numpy()
        scores1 = out2["scores"].detach().cpu().numpy()

        idx0_np = self._select_indices(m0, scores0)
        idx1_np = self._select_indices(m1, scores1)

        idx0_t = torch.as_tensor(idx0_np, device=out1["descriptors"].device, dtype=torch.long)
        idx1_t = torch.as_tensor(idx1_np, device=out2["descriptors"].device, dtype=torch.long)

        k0 = out1["keypoints"][idx0_t]
        k1 = out2["keypoints"][idx1_t]
        d0 = out1["descriptors"][idx0_t]
        d1 = out2["descriptors"][idx1_t]

        midx0, midx1 = self.match(d0, d1, min_cossim=min_cossim)

        return k0[midx0].cpu().numpy(), k1[midx1].cpu().numpy()
