"""Reusable customer intelligence algorithms: Dunn index and item-based collaborative filtering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def compute_dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact Dunn index: min inter-cluster distance / max intra-cluster diameter."""
    dists = cdist(X, X, metric="euclidean")
    unique_clusters = np.unique(labels)

    max_intra = 0.0
    for c in unique_clusters:
        idx = np.where(labels == c)[0]
        if len(idx) > 1:
            sub = dists[np.ix_(idx, idx)]
            diam = float(sub.max())
            if diam > max_intra:
                max_intra = diam

    min_inter = np.inf
    for i_pos, c1 in enumerate(unique_clusters):
        idx1 = np.where(labels == c1)[0]
        for c2 in unique_clusters[i_pos + 1 :]:
            idx2 = np.where(labels == c2)[0]
            inter = float(dists[np.ix_(idx1, idx2)].min())
            if inter < min_inter:
                min_inter = inter

    if max_intra <= 0.0 or not np.isfinite(min_inter):
        return 0.0
    return float(min_inter / max_intra)


class ItemBasedCF:
    """Mean-centred item-based cosine collaborative filtering with exact top-k neighbour rule."""

    def __init__(self, k_neighbors: int = 10) -> None:
        self.k_neighbors = k_neighbors
        self.global_mean_: float = 0.0
        self.user_means_: dict[int, float] = {}
        self.user_centred_: dict[int, dict[int, float]] = {}
        self.item_ids_: list[int] = []
        self.item_to_pos_: dict[int, int] = {}
        self.sim_matrix_: np.ndarray = np.empty((0, 0))

    def fit(self, ratings_df: pd.DataFrame, all_item_ids: list[int] | None = None) -> "ItemBasedCF":
        self.global_mean_ = float(ratings_df["rating"].mean())
        item_ids = sorted(
            set(all_item_ids) if all_item_ids is not None else set(ratings_df["restaurant_id"].astype(int))
        )
        self.item_ids_ = item_ids
        self.item_to_pos_ = {rid: idx for idx, rid in enumerate(item_ids)}

        user_ids = sorted(ratings_df["user_id"].astype(int).unique())
        user_to_pos = {uid: idx for idx, uid in enumerate(user_ids)}

        mat = np.zeros((len(user_ids), len(item_ids)), dtype=float)
        self.user_means_ = {}
        self.user_centred_ = {}

        for uid, grp in ratings_df.groupby("user_id"):
            uid_int = int(uid)
            u_mean = float(grp["rating"].mean())
            self.user_means_[uid_int] = u_mean
            u_pos = user_to_pos[uid_int]
            centred_map: dict[int, float] = {}
            for rid, r in zip(grp["restaurant_id"].astype(int), grp["rating"].astype(float)):
                c_val = r - u_mean
                centred_map[int(rid)] = c_val
                mat[u_pos, self.item_to_pos_[int(rid)]] = c_val
            self.user_centred_[uid_int] = centred_map

        # Item-item cosine similarity between mean-centred columns (unrated = 0)
        norms = np.linalg.norm(mat, axis=0)
        dot = mat.T @ mat
        denom = np.outer(norms, norms)
        sim = np.zeros_like(dot, dtype=float)
        valid = denom > 0.0
        sim[valid] = dot[valid] / denom[valid]
        self.sim_matrix_ = sim
        return self

    def predict_one(self, user_id: int, restaurant_id: int) -> float:
        uid = int(user_id)
        rid = int(restaurant_id)
        if uid not in self.user_means_:
            return self.global_mean_
        u_mean = self.user_means_[uid]
        if rid not in self.item_to_pos_:
            return u_mean

        target_pos = self.item_to_pos_[rid]
        rated_items = self.user_centred_[uid]
        candidates: list[tuple[float, int, float]] = []
        for j_rid, c_rating in rated_items.items():
            if j_rid == rid or j_rid not in self.item_to_pos_:
                continue
            s = float(self.sim_matrix_[target_pos, self.item_to_pos_[j_rid]])
            if s > 0.0:
                candidates.append((s, j_rid, c_rating))

        if not candidates:
            return u_mean

        # Keep at most k_neighbors highest similarity; break ties by smaller restaurant_id
        candidates.sort(key=lambda x: (-x[0], x[1]))
        top_k = candidates[: self.k_neighbors]
        num = sum(s * c_r for s, _, c_r in top_k)
        den = sum(abs(s) for s, _, _ in top_k)
        if den <= 0.0:
            return u_mean
        return float(u_mean + num / den)

    def top_n_recommendations(self, user_id: int, n: int = 5) -> list[tuple[int, float]]:
        uid = int(user_id)
        already_rated = set(self.user_centred_.get(uid, {}).keys())
        scored: list[tuple[int, float]] = []
        for rid in self.item_ids_:
            if rid in already_rated:
                continue
            scored.append((rid, self.predict_one(uid, rid)))
        scored.sort(key=lambda x: (-round(x[1], 6), x[0]))
        return scored[:n]
