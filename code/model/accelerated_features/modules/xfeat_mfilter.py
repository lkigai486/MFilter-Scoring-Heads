import os
import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.xfeat import XFeat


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


class ConvSEBlock(nn.Module):
    """Lightweight squeeze-and-excitation channel interaction for 1D features."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(1, int(channels) // int(reduction))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        w = self.sigmoid(self.fc2(self.relu(self.fc1(self.pool(x)))))
        return x * w


class GlobalDenseMix1D(nn.Module):


    def __init__(self, in_channels, out_channels, length, rank):
        super().__init__()
        self.down = nn.Linear(length, rank, bias=False)
        self.up = nn.Linear(rank, length, bias=False)
        self.channel = nn.Linear(in_channels, out_channels, bias=True)

    def forward(self, x):
        mixed = self.up(self.down(x))
        return self.channel(mixed.transpose(1, 2)).transpose(1, 2).contiguous()


class ConvResBlock(nn.Module):
    """Two-conv block with an optional same-length identity skip."""

    def __init__(self, channels, kernel_size=3, dropout=0.10, use_skip=True, mixer=None):
        super().__init__()
        self.use_skip = bool(use_skip)
        pad = int(kernel_size) // 2
        if mixer is None:
            def mixer(i, o):
                return nn.Conv1d(i, o, kernel_size=kernel_size, stride=1, padding=pad)
        self.conv1 = mixer(channels, channels)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = mixer(channels, channels)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.drop(self.relu(self.bn1(self.conv1(x))))
        y = self.bn2(self.conv2(y))
        return self.relu(x + y if self.use_skip else y)


class Conv1DMFilterHead(nn.Module):


    def __init__(self, input_dim=31, hidden_dim=64, dropout=0.10,
                 channels=None, kernel_size=5, pool="max", interaction="none",
                 residual=False, multi_scale=False, use_skip=True, dense_rank=None):
        super().__init__()
        self.input_dim = int(input_dim)
        if channels is None:
            c1 = max(4, int(hidden_dim) // 8)
            c2 = max(8, int(hidden_dim) // 4)
        else:
            c1, c2 = int(channels[0]), int(channels[1])
        kernel_size = int(kernel_size)
        pad = kernel_size // 2
        pool = str(pool).lower()
        interaction = str(interaction).lower()
        self.residual = bool(residual)
        self.multi_scale = bool(multi_scale)
        self.use_skip = bool(use_skip)
        if not self.use_skip and not self.residual:
            raise ValueError("use_skip=False requires the six-convolution topology (residual=True)")
        if self.multi_scale and not self.residual:
            raise ValueError("multi_scale=True currently requires residual=True")
        self.channels = (c1, c2)
        self.conv_config = {
            "channels": [c1, c2],
            "kernel_size": kernel_size,
            "pool": pool,
            "interaction": interaction,
            "residual": self.residual,
            "multi_scale": self.multi_scale,
            "use_skip": self.use_skip,
        }

        if dense_rank is not None:
            if not self.residual or self.multi_scale or interaction != "none" or int(dense_rank) < 1:
                raise ValueError("dense_rank requires the residual layout with no SE or multiscale fusion")
            self.conv_config["dense_rank"] = int(dense_rank)

        if not self.residual:
            layers = [
                nn.Conv1d(1, c1, kernel_size=kernel_size, stride=1, padding=pad),
                nn.BatchNorm1d(c1),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Conv1d(c1, c2, kernel_size=kernel_size, stride=1, padding=pad),
                nn.BatchNorm1d(c2),
                nn.ReLU(inplace=True),
            ]
            if pool == "max":
                layers.append(nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True))
            elif pool == "avg":
                layers.append(nn.AvgPool1d(kernel_size=2, stride=2, ceil_mode=True))
            elif pool in ("none", "no", "off"):
                pass
            else:
                raise ValueError(f"Unknown pool type: {pool}")
            layers.extend([
                nn.Conv1d(c2, c2, kernel_size=kernel_size, stride=1, padding=pad),
                nn.BatchNorm1d(c2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Conv1d(c2, c1, kernel_size=kernel_size, stride=1, padding=pad),
                nn.BatchNorm1d(c1),
                nn.ReLU(inplace=True),
            ])
            if interaction == "se":
                layers.append(ConvSEBlock(c1))
            elif interaction not in ("none", "no", "off"):
                raise ValueError(f"Unknown interaction type: {interaction}")
            layers.extend([
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(c1, 1, kernel_size=1, stride=1, padding=0),
            ])
            self.net = nn.Sequential(*layers)
        else:
            if pool == "max":
                self.pool = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
            elif pool == "avg":
                self.pool = nn.AvgPool1d(kernel_size=2, stride=2, ceil_mode=True)
            elif pool in ("none", "no", "off"):
                self.pool = nn.Identity()
            else:
                raise ValueError(f"Unknown pool type: {pool}")
            def layer_factory(length):
                if dense_rank is None:
                    return lambda i, o: nn.Conv1d(i, o, kernel_size=kernel_size, stride=1, padding=pad)
                return lambda i, o: GlobalDenseMix1D(i, o, length, int(dense_rank))

            pre = layer_factory(self.input_dim)
            post = layer_factory((self.input_dim + 1) // 2 if pool in ("max", "avg") else self.input_dim)
            self.stem = nn.Sequential(
                pre(1, c1),
                nn.BatchNorm1d(c1),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            self.res1 = ConvResBlock(c1, kernel_size=kernel_size, dropout=dropout, use_skip=self.use_skip, mixer=pre)
            self.transition = nn.Sequential(
                post(c1, c2),
                nn.BatchNorm1d(c2),
                nn.ReLU(inplace=True),
            )
            self.res2 = ConvResBlock(c2, kernel_size=kernel_size, dropout=dropout, use_skip=self.use_skip, mixer=post)
            if self.multi_scale:
                self.fuse = nn.Sequential(
                    nn.Conv1d(c1 + c2, c2, kernel_size=1),
                    nn.BatchNorm1d(c2),
                    nn.ReLU(inplace=True),
                )
                se_channels = c2
            else:
                self.fuse = nn.Identity()
                se_channels = c2
            if interaction == "se":
                self.interaction = ConvSEBlock(se_channels)
            elif interaction in ("none", "no", "off"):
                self.interaction = nn.Identity()
            else:
                raise ValueError(f"Unknown interaction type: {interaction}")
            if dense_rank is None:
                self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(c2, 1, kernel_size=1))
            else:

                self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(1),
                                          nn.Linear(c2, 1), nn.Unflatten(1, (1, 1)))

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(f"Conv1DMFilterHead expects [B,{self.input_dim}], got {tuple(x.shape)}")
        if not self.residual:
            return self.net(x).squeeze(1).squeeze(-1)
        low = self.stem(x)
        h = self.res1(low)
        h = self.pool(h)
        low_small = F.adaptive_avg_pool1d(low, h.shape[-1]) if self.multi_scale else None
        h = self.transition(h)
        h = self.res2(h)
        if self.multi_scale:
            h = self.fuse(torch.cat([low_small, h], dim=1))
        h = self.interaction(h)
        return self.head(h).squeeze(1).squeeze(-1)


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
        "score_over_grid_mean": (scores / (grid_score_mean + 1e-6)).astype(np.float32),
        "score_over_grid_max": (scores / (grid_score_max + 1e-6)).astype(np.float32),
        "score_percentile_global": _rank_percentile_desc(scores).astype(np.float32),
        "score_percentile_grid": score_percentile_grid.astype(np.float32),
        "image_grid_occupancy": np.full(n, image_grid_occupancy, dtype=np.float32),
        "image_grid_entropy": np.full(n, image_grid_entropy, dtype=np.float32),
        "image_score_entropy": np.full(n, image_score_entropy, dtype=np.float32),
    }


class XFeatMFilter(XFeat):


    def __init__(
        self,
        m_model_path=None,
        m_scaler_path=None,
        weights=None,
        top_k=4096,
        retain_ratio=0.90,
        min_keep=100,
        alpha=1.5,
        grid_size=8,
        device="cuda",
    ):
        if weights is None:
            super().__init__(top_k=top_k)
        else:
            super().__init__(weights=weights, top_k=top_k)

        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.net.to(self.dev)
        self.source_top_k = top_k
        self.retain_ratio = float(retain_ratio)
        self.min_keep = int(min_keep)
        self.alpha = float(alpha)
        self.grid_size = grid_size

        self.m_device = torch.device(device if torch.cuda.is_available() else "cpu")

        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if m_model_path is None:
            m_model_path = os.path.join(package_root, "weights", "m_head_pairaware.pt")
        if m_scaler_path is None:
            m_scaler_path = os.path.join(package_root, "weights", "scaler.joblib")

        ckpt = torch.load(m_model_path, map_location=self.m_device)
        self.feature_cols = ckpt["feature_cols"]
        input_dim = ckpt.get("input_dim", ckpt.get("in_dim", len(self.feature_cols)))
        hidden_dim = ckpt.get("hidden_dim", 64)
        dropout = ckpt.get("dropout", 0.10)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt.get("model")))

        model_type = str(ckpt.get("model_type", "mlp")).lower()
        if model_type in ("conv1d", "conv1d_mfilterhead", "residual_dense"):
            conv_config = ckpt.get("conv_config", {}) or {}
            if (model_type == "residual_dense") != (conv_config.get("dense_rank") is not None):
                raise ValueError("Checkpoint model_type and mixer configuration disagree")
            self.m_model = Conv1DMFilterHead(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                **conv_config,
            ).to(self.m_device)
        elif model_type in ("mlp", "mlpbinaryhead", "mlpbinaryheadcompat"):
            self.m_model = MLPBinaryHeadCompat(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            ).to(self.m_device)
        else:
            raise ValueError(f"Unknown MFilter head model_type: {model_type}")
        self.m_model.load_state_dict(state)
        self.m_model.eval()

        self.scaler = joblib.load(m_scaler_path)

        print(
            f"[XFeatMFilter] top_k={self.source_top_k}, retain_ratio={self.retain_ratio}, "
            f"min_keep={self.min_keep}, input_dim={input_dim}"
        )

    def _pair_features_one_side(self, basic_a, basic_b, sim_t):
        n_a, n_b = sim_t.shape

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

        return pd.DataFrame({c: rows[c] for c in self.feature_cols})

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

        X0_df = self._pair_features_one_side(basic0, basic1, sim01)
        X1_df = self._pair_features_one_side(basic1, basic0, sim01.t())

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

    @torch.inference_mode()
    def match_xfeat_mfilter(self, img1, img2, top_k=None, min_cossim=-1):
        if top_k is None:
            top_k = self.source_top_k

        img1_np = img1
        img2_np = img2

        img1_t = self.parse_input(img1)
        img2_t = self.parse_input(img2)

        out1 = self.detectAndCompute(img1_t, top_k=top_k)[0]
        out2 = self.detectAndCompute(img2_t, top_k=top_k)[0]

        idxs0, idxs1 = self.match(
            out1["descriptors"],
            out2["descriptors"],
            min_cossim=min_cossim,
        )

        n_matches = len(idxs0)
        if n_matches == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)


        if self.retain_ratio >= 0.999:
            return (
                out1["keypoints"][idxs0].cpu().numpy(),
                out2["keypoints"][idxs1].cpu().numpy(),
            )

        m0, m1 = self._predict_m_scores(out1, out2, img1_np.shape, img2_np.shape)

        desc0_m = out1["descriptors"][idxs0]
        desc1_m = out2["descriptors"][idxs1]
        sim_m = torch.sum(desc0_m * desc1_m, dim=1).detach().cpu().numpy().astype(np.float32)

        idxs0_np = idxs0.detach().cpu().numpy()
        idxs1_np = idxs1.detach().cpu().numpy()

        endpoint_score = (
            np.maximum(m0[idxs0_np], 1e-8)
            * np.maximum(m1[idxs1_np], 1e-8)
        ) ** self.alpha
        match_score = sim_m * endpoint_score

        keep_n = int(np.ceil(self.retain_ratio * n_matches))
        keep_n = min(n_matches, max(self.min_keep, keep_n))
        keep = np.argsort(-match_score)[:keep_n]

        keep_t = torch.as_tensor(keep, device=idxs0.device, dtype=torch.long)

        idxs0_keep = idxs0[keep_t]
        idxs1_keep = idxs1[keep_t]

        return (
            out1["keypoints"][idxs0_keep].cpu().numpy(),
            out2["keypoints"][idxs1_keep].cpu().numpy(),
        )
