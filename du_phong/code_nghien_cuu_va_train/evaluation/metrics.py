from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from thiho.evaluation.trial_sets import TrialSet
from thiho.scoring.routing import ModelRouter


@dataclass(frozen=True)
class SingleMetricRow:
    config_name: str
    dataset_name: str
    n_genuine: int
    n_fake: int
    caught_fp1: int
    caught_fp1_pct: float
    caught_fp3: int
    caught_fp3_pct: float
    median_g: float
    mad_g: float
    tau_z2: float
    z2_fp: int
    z2_caught: int
    z2_caught_pct: float
    auroc: float


@dataclass(frozen=True)
class ComboMetricRow:
    rule_name: str
    dataset_name: str
    n_genuine: int
    n_fake: int
    fp: int
    caught: int
    caught_pct: float


@dataclass(frozen=True)
class LeakDiagRow:
    model_name: str
    group: str
    n_fake: int
    caught_fp1: int
    caught_fp1_pct: float
    z2_caught: int
    z2_caught_pct: float


def compute_single_metrics(
    config_name: str,
    dataset_name: str,
    sets: list[TrialSet],
    scores: np.ndarray,
    mad_scale: float = 1.4826,
    z_threshold: float = -2.0,
) -> SingleMetricRow:
    y = np.array([s.y for s in sets], dtype=np.int32)
    g = np.sort(scores[y == 0])
    f = scores[y == 1]

    n_g = len(g)
    n_f = len(f)
    if n_g < 2 or n_f == 0:
        raise ValueError("Không đủ bộ thật/bộ giả để tính chỉ số")

    caught_fp1 = int(np.sum(f < g[1])) if n_g > 1 else 0
    caught_fp3 = int(np.sum(f < g[3])) if n_g > 3 else int(np.sum(f <= g[-1]))

    med = float(np.median(g))
    mad = float(mad_scale * np.median(np.abs(g - med)))
    tau = float(med + z_threshold * mad)

    z2_fp = int(np.sum(g < tau))
    z2_caught = int(np.sum(f < tau))
    auroc = float(roc_auc_score(y, -scores))

    return SingleMetricRow(
        config_name=config_name,
        dataset_name=dataset_name,
        n_genuine=n_g,
        n_fake=n_f,
        caught_fp1=caught_fp1,
        caught_fp1_pct=100.0 * caught_fp1 / n_f,
        caught_fp3=caught_fp3,
        caught_fp3_pct=100.0 * caught_fp3 / n_f,
        median_g=med,
        mad_g=mad,
        tau_z2=tau,
        z2_fp=z2_fp,
        z2_caught=z2_caught,
        z2_caught_pct=100.0 * z2_caught / n_f,
        auroc=auroc,
    )


def _model_flags(
    sets: list[TrialSet],
    scores: np.ndarray,
    mad_scale: float = 1.4826,
    z_threshold: float = -2.0,
) -> np.ndarray:
    y = np.array([s.y for s in sets], dtype=np.int32)
    g = scores[y == 0]
    med = float(np.median(g))
    mad = float(mad_scale * np.median(np.abs(g - med)))
    tau = float(med + z_threshold * mad)
    return scores < tau


def compute_combo_metrics(
    dataset_name: str,
    sets: list[TrialSet],
    scores_by_model: dict[str, np.ndarray],
    mad_scale: float = 1.4826,
    z_threshold: float = -2.0,
) -> tuple[list[ComboMetricRow], dict[str, int]]:
    y = np.array([s.y for s in sets], dtype=np.int32)
    g_mask = y == 0
    f_mask = y == 1
    n_g = int(np.sum(g_mask))
    n_f = int(np.sum(f_mask))

    flags = {
        m: _model_flags(sets, sc, mad_scale=mad_scale, z_threshold=z_threshold)
        for m, sc in scores_by_model.items()
    }

    rows: list[ComboMetricRow] = []
    breakdown: dict[str, int] = {}

    def _add(name: str, mask: np.ndarray) -> None:
        fp = int(np.sum(mask[g_mask]))
        caught = int(np.sum(mask[f_mask]))
        rows.append(
            ComboMetricRow(
                rule_name=name,
                dataset_name=dataset_name,
                n_genuine=n_g,
                n_fake=n_f,
                fp=fp,
                caught=caught,
                caught_pct=100.0 * caught / n_f if n_f > 0 else 0.0,
            )
        )

    if "M1" in flags and "M2" in flags:
        f1, f2 = flags["M1"], flags["M2"]
        _add("M1 hoặc M2", f1 | f2)
        _add("M1 và M2", f1 & f2)
        breakdown["chi_M1"] = int(np.sum((f1 & ~f2)[f_mask]))
        breakdown["chi_M2"] = int(np.sum((~f1 & f2)[f_mask]))
        breakdown["ca_M1_M2"] = int(np.sum((f1 & f2)[f_mask]))

    if {"M0", "M1", "M2"}.issubset(flags):
        f0, f1, f2 = flags["M0"], flags["M1"], flags["M2"]
        cnt = f0.astype(np.int32) + f1.astype(np.int32) + f2.astype(np.int32)
        _add("Ít nhất 1 trong 3 (M0, M1, M2)", cnt >= 1)
        _add("Ít nhất 2 trong 3 (M0, M1, M2)", cnt >= 2)
        _add("Cả 3 cùng báo (M0, M1, M2)", cnt == 3)
        breakdown["chi_M0_ngoai_M1_M2"] = int(np.sum((f0 & ~(f1 | f2))[f_mask]))

    return rows, breakdown


def compute_leak_diagnostics(
    model_name: str,
    sets: list[TrialSet],
    scores: np.ndarray,
    router: ModelRouter,
    mad_scale: float = 1.4826,
    z_threshold: float = -2.0,
) -> list[LeakDiagRow]:
    y = np.array([s.y for s in sets], dtype=np.int32)
    g = np.sort(scores[y == 0])
    thresh_fp1 = float(g[1])
    med = float(np.median(g))
    mad = float(mad_scale * np.median(np.abs(g - med)))
    tau_z2 = float(med + z_threshold * mad)

    learned_scores: list[float] = []
    unlearned_scores: list[float] = []

    for idx, s in enumerate(sets):
        if s.y != 1 or s.impostor_mssv is None:
            continue
        w = router.select_weight(s.claimed)
        if s.impostor_mssv in w.trained_mssvs:
            learned_scores.append(float(scores[idx]))
        else:
            unlearned_scores.append(float(scores[idx]))

    out: list[LeakDiagRow] = []
    for label, vals in (("Đã được học", learned_scores), ("Chưa được học", unlearned_scores)):
        arr = np.array(vals, dtype=np.float64)
        n = len(arr)
        if n == 0:
            continue
        c_fp1 = int(np.sum(arr < thresh_fp1))
        c_z2 = int(np.sum(arr < tau_z2))
        out.append(
            LeakDiagRow(
                model_name=model_name,
                group=label,
                n_fake=n,
                caught_fp1=c_fp1,
                caught_fp1_pct=100.0 * c_fp1 / n,
                z2_caught=c_z2,
                z2_caught_pct=100.0 * c_z2 / n,
            )
        )
    return out
