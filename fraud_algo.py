from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb


@dataclass
class FraudConfig:
    cost_fp: float = 5.0
    cost_fn: float = 50.0
    min_tau: float = 0.20
    min_target_ratio: float = 0.25
    under_sampling_ratio: float = 0.5
    n_splits: int = 4
    window_size: int = 4000
    drift_psi_threshold: float = 0.20
    retrain_cooldown: int = 2
    pr_auc_drop_threshold: float = 0.03
    random_state: int = 42


def generate_fraud_stream(n_rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n_rows)
    shift = np.where(t >= 7500, 1.35, 0.0)

    amount = rng.lognormal(mean=3.6 + 0.25 * shift, sigma=0.9, size=n_rows)
    tx_velocity_1h = rng.poisson(lam=1.8 + 0.7 * shift, size=n_rows)
    distance_km = rng.exponential(scale=18.0 * (1.0 + 0.35 * shift), size=n_rows)
    hour = (t // 120) % 24
    is_night = ((hour <= 5) | (hour >= 23)).astype(float)

    logit = (
        -5.4
        + 0.012 * np.clip(amount, 0, 500)
        + 0.45 * tx_velocity_1h
        + 0.025 * np.clip(distance_km, 0, 200)
        + 1.1 * is_night
    )
    prob_fraud = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = rng.binomial(1, prob_fraud)

    return pd.DataFrame({
        "tx_id": [f"TX_{i:06d}" for i in range(n_rows)],
        "amount": amount,
        "tx_velocity_1h": tx_velocity_1h,
        "distance_km": distance_km,
        "hour": hour,
        "is_night": is_night,
        "is_fraud": is_fraud,
    })


def dynamic_resample_np(X: np.ndarray, y: np.ndarray, cfg: FraudConfig) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(cfg.random_state)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return X, y

    ratio = len(pos_idx) / max(len(neg_idx), 1)
    X_cur, y_cur = X.copy(), y.copy()

    if ratio < cfg.min_target_ratio:
        target_ratio = min(cfg.min_target_ratio, max(ratio * 5.0, 0.05))
        desired_pos = int(len(neg_idx) * target_ratio)
        if desired_pos > len(pos_idx):
            add_idx = rng.choice(pos_idx, size=desired_pos - len(pos_idx), replace=True)
            noise = rng.normal(0.0, 0.01, size=(len(add_idx), X.shape[1]))
            X_cur = np.vstack([X_cur, X[add_idx] + noise])
            y_cur = np.concatenate([y_cur, np.ones(len(add_idx), dtype=y.dtype)])

    pos_i = np.where(y_cur == 1)[0]
    neg_i = np.where(y_cur == 0)[0]
    desired_neg = int(len(pos_i) / max(cfg.under_sampling_ratio, 0.05))
    if desired_neg < len(neg_i):
        keep_neg = rng.choice(neg_i, size=desired_neg, replace=False)
        keep_idx = np.concatenate([pos_i, keep_neg])
        perm = rng.permutation(len(keep_idx))
        X_cur = X_cur[keep_idx[perm]]
        y_cur = y_cur[keep_idx[perm]]

    return X_cur, y_cur


def compute_pr_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def time_series_splits(n_rows: int, n_splits: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    fold_size = n_rows // (n_splits + 1)
    splits = []
    for k in range(1, n_splits + 1):
        tr_end = fold_size * k
        va_end = n_rows if k == n_splits else fold_size * (k + 1)
        tr_idx = np.arange(0, tr_end)
        va_idx = np.arange(tr_end, va_end)
        if len(va_idx) > 0:
            splits.append((tr_idx, va_idx))
    return splits


class DynamicFraudAlgorithm:
    def __init__(self, cfg: FraudConfig):
        self.cfg = cfg
        self.models: Dict[str, object] = {}
        self.weights: Dict[str, float] = {
            "xgb_deep": 1 / 3,
            "xgb_shallow": 1 / 3,
            "lgb_dart": 1 / 3,
        }
        self.tau_star: float = max(0.5, cfg.min_tau)
        self.baseline_dist: Dict[str, np.ndarray] = {}
        self.last_pr_auc: float | None = None
        self.batches_since_retrain: int = 999

    def _init_models(self, y_res: np.ndarray) -> Dict[str, object]:
        pos = max(int(np.sum(y_res == 1)), 1)
        neg = max(int(np.sum(y_res == 0)), 1)
        spw = neg / pos

        return {
            "xgb_deep": xgb.XGBClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=spw,
                eval_metric="logloss",
                tree_method="hist",
                random_state=self.cfg.random_state,
                n_jobs=-1,
            ),
            "xgb_shallow": xgb.XGBClassifier(
                n_estimators=300,
                learning_rate=0.04,
                max_depth=3,
                subsample=0.7,
                colsample_bytree=0.6,
                scale_pos_weight=spw,
                eval_metric="logloss",
                tree_method="hist",
                random_state=self.cfg.random_state + 1,
                n_jobs=-1,
            ),
            "lgb_dart": lgb.LGBMClassifier(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                extra_trees=True,
                class_weight="balanced",
                random_state=self.cfg.random_state + 2,
                n_jobs=-1,
                verbose=-1,
            ),
        }

    def _optimize_tau(self, y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
        best_tau, best_cost = self.cfg.min_tau, float("inf")
        for tau in np.linspace(self.cfg.min_tau, 0.95, 151):
            pred = (probs >= tau).astype(int)
            fp = int(np.sum((pred == 1) & (y_true == 0)))
            fn = int(np.sum((pred == 0) & (y_true == 1)))
            cost = fp * self.cfg.cost_fp + fn * self.cfg.cost_fn
            if cost < best_cost:
                best_cost, best_tau = cost, float(tau)
        return best_tau, best_cost

    @staticmethod
    def _psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, buckets + 1)))
        if len(edges) < 3:
            return 0.0
        e_cnt, _ = np.histogram(expected, bins=edges)
        a_cnt, _ = np.histogram(actual, bins=edges)
        e_pct = np.clip(e_cnt / max(len(expected), 1), 1e-6, 1.0)
        a_pct = np.clip(a_cnt / max(len(actual), 1), 1e-6, 1.0)
        return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

    def fit_dynamic(self, X: pd.DataFrame, y: np.ndarray) -> Dict[str, float]:
        X_arr = X.to_numpy(dtype=float)
        splits = time_series_splits(len(X_arr), self.cfg.n_splits)
        oof_records: List[Tuple[np.ndarray, Dict[str, np.ndarray]]] = []

        for tr_idx, va_idx in splits:
            X_res, y_res = dynamic_resample_np(X_arr[tr_idx], y[tr_idx], self.cfg)
            fold_models = self._init_models(y_res)
            va_probs = {}
            for name, model in fold_models.items():
                model.fit(X_res, y_res)
                va_probs[name] = model.predict_proba(X_arr[va_idx])[:, 1]
            oof_records.append((y[va_idx], va_probs))

        y_oof = np.concatenate([r[0] for r in oof_records])
        scores = {}
        for name in ["xgb_deep", "xgb_shallow", "lgb_dart"]:
            p_oof = np.concatenate([r[1][name] for r in oof_records])
            scores[name] = max(compute_pr_auc_np(y_oof, p_oof), 1e-6)

        total = sum(scores.values())
        self.weights = {k: v / total for k, v in scores.items()}

        X_fin, y_fin = dynamic_resample_np(X_arr, y, self.cfg)
        self.models = self._init_models(y_fin)
        for model in self.models.values():
            model.fit(X_fin, y_fin)

        blended_oof = np.zeros_like(y_oof, dtype=float)
        for name, w in self.weights.items():
            p_oof = np.concatenate([r[1][name] for r in oof_records])
            blended_oof += w * p_oof
        self.tau_star, min_cost = self._optimize_tau(y_oof, blended_oof)

        self.baseline_dist = {col: X[col].dropna().to_numpy() for col in X.columns}
        self.batches_since_retrain = 0
        return {
            "oof_pr_auc_weighted": round(compute_pr_auc_np(y_oof, blended_oof), 4),
            "tau_star": round(self.tau_star, 4),
            "oof_min_cost": round(min_cost, 2),
        }

    def predict_transaction(self, X: pd.DataFrame) -> pd.DataFrame:
        X_arr = X.to_numpy(dtype=float)
        probs = {name: m.predict_proba(X_arr)[:, 1] for name, m in self.models.items()}
        p_final = sum(self.weights[name] * probs[name] for name in self.weights)
        decision = np.where(p_final >= self.tau_star, "BLOCK", "APPROVE")
        return pd.DataFrame({**probs, "p_final": p_final, "decision": decision}, index=X.index)

    def online_update(
        self,
        X_recent: pd.DataFrame,
        history_X: pd.DataFrame,
        history_y: np.ndarray,
        recent_pr_auc: float | None = None,
    ) -> Dict[str, object]:
        psi_map = {
            col: self._psi(self.baseline_dist[col], X_recent[col].dropna().to_numpy())
            for col in self.baseline_dist
            if col in X_recent.columns
        }
        max_psi = max(psi_map.values(), default=0.0)
        drifted = [c for c, v in psi_map.items() if v >= self.cfg.drift_psi_threshold]

        perf_dropped = False
        if recent_pr_auc is not None and self.last_pr_auc is not None:
            perf_dropped = (self.last_pr_auc - recent_pr_auc) >= self.cfg.pr_auc_drop_threshold
        if recent_pr_auc is not None:
            self.last_pr_auc = recent_pr_auc

        cooldown_ok = self.batches_since_retrain >= self.cfg.retrain_cooldown
        should_retrain = cooldown_ok and (len(drifted) > 0 or perf_dropped)

        retrained = False
        metrics = {}
        if should_retrain:
            X_win = history_X.iloc[-self.cfg.window_size:].reset_index(drop=True)
            y_win = history_y[-self.cfg.window_size:]
            metrics = self.fit_dynamic(X_win, y_win)
            retrained = True
        else:
            self.batches_since_retrain += 1

        return {
            "retrained": retrained,
            "perf_dropped": perf_dropped,
            "max_psi": round(max_psi, 4),
            "drifted_cols": drifted,
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "tau_star": round(self.tau_star, 4),
            "metrics": metrics,
        }
