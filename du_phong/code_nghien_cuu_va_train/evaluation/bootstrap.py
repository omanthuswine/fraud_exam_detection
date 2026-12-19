from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thiho.evaluation.trial_sets import TrialSet


@dataclass(frozen=True)
class BootstrapComparison:
    pair_name: str
    diff_fp1_obs: float
    ci_fp1_low: float
    ci_fp1_high: float
    diff_fp3_obs: float
    ci_fp3_low: float
    ci_fp3_high: float


def _rate_at_fp_k(
    g_scores: np.ndarray,
    f_scores: np.ndarray,
    k: int,
) -> float:
    g_sorted = np.sort(g_scores)
    thresh = g_sorted[min(k, len(g_sorted) - 1)]
    return 100.0 * float(np.mean(f_scores < thresh))


def student_bootstrap(
    sets: list[TrialSet],
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    pair_name: str,
    n_boot: int = 300,
    seed: int = 0,
) -> BootstrapComparison:
    owners = sorted({s.claimed for s in sets if s.y == 0})
    owner_to_g_idx: dict[str, int] = {}
    owner_to_f_idx: dict[str, list[int]] = {o: [] for o in owners}

    for idx, s in enumerate(sets):
        if s.y == 0:
            owner_to_g_idx[s.claimed] = idx
        elif s.claimed in owner_to_f_idx:
            owner_to_f_idx[s.claimed].append(idx)

    g_all_a = np.array([scores_a[owner_to_g_idx[o]] for o in owners], dtype=np.float64)
    g_all_b = np.array([scores_b[owner_to_g_idx[o]] for o in owners], dtype=np.float64)
    f_all_idx = [i for o in owners for i in owner_to_f_idx[o]]
    f_all_a = scores_a[f_all_idx]
    f_all_b = scores_b[f_all_idx]

    obs_fp1 = _rate_at_fp_k(g_all_a, f_all_a, 1) - _rate_at_fp_k(g_all_b, f_all_b, 1)
    obs_fp3 = _rate_at_fp_k(g_all_a, f_all_a, 3) - _rate_at_fp_k(g_all_b, f_all_b, 3)

    rng = np.random.default_rng(seed)
    diffs_fp1 = np.zeros(n_boot, dtype=np.float64)
    diffs_fp3 = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        picked = rng.choice(len(owners), size=len(owners), replace=True)
        gb_a = g_all_a[picked]
        gb_b = g_all_b[picked]
        fb_indices = [i for pos in picked for i in owner_to_f_idx[owners[int(pos)]]]
        fb_a = scores_a[fb_indices]
        fb_b = scores_b[fb_indices]

        diffs_fp1[b] = _rate_at_fp_k(gb_a, fb_a, 1) - _rate_at_fp_k(gb_b, fb_b, 1)
        diffs_fp3[b] = _rate_at_fp_k(gb_a, fb_a, 3) - _rate_at_fp_k(gb_b, fb_b, 3)

    ci1 = np.percentile(diffs_fp1, [2.5, 97.5])
    ci3 = np.percentile(diffs_fp3, [2.5, 97.5])
    return BootstrapComparison(
        pair_name=pair_name,
        diff_fp1_obs=float(obs_fp1),
        ci_fp1_low=float(ci1[0]),
        ci_fp1_high=float(ci1[1]),
        diff_fp3_obs=float(obs_fp3),
        ci_fp3_low=float(ci3[0]),
        ci_fp3_high=float(ci3[1]),
    )
