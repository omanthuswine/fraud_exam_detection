"""Nhánh 2 (Đầu trang): Tách sạch ô Họ tên, Ngày sinh, Chữ ký (96x256) và chấm độc lập qua mô hình H1 (z_hoten)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from thiho.config import Config
from thiho.essay_engine import (
    ClassDecision,
    LoadedWeights,
    ModelRouter,
    SetResult,
    bw_batch_to_tensor,
    compute_class_decision,
)
from thiho.preprocess import Exam

STRIP_H = 96
STRIP_W = 256
GRID_H = STRIP_H // 16   # 6
GRID_W = STRIP_W // 16   # 16

SLOT_SPECS: tuple[tuple[str, float, float], ...] = (
    ("name", 1.0, 1.38),
    ("name_first", 0.6, 1.45),
    ("name_last", 0.7, 1.45),
    ("dob", 0.8, 1.35),
    ("dob_year", 0.5, 1.45),
    ("sig", 1.0, 2.20),
)


# ==================== 1. CẮT THÔNG MINH Ô HỌ TÊN, NGÀY SINH & CHỮ KÝ ====================

@dataclass
class HeaderFields:
    fields: dict[str, np.ndarray]
    widths: dict[str, int]
    notes: list[str]

    @property
    def usable(self) -> bool:
        return "name" in self.fields and len(self.fields) >= 2


def _detect_baselines(lh_long: np.ndarray, rough_ink: np.ndarray, h: int) -> tuple[int, int, int, int]:
    ys = np.where((lh_long > 0).sum(axis=1) > 200)[0]
    groups: list[list[int]] = []
    for raw_y in ys:
        y = int(raw_y)
        if not groups or y - groups[-1][-1] > 8:
            groups.append([y])
        else:
            groups[-1].append(y)
    line_ys = [int(round(float(np.mean(g)))) for g in groups]

    best_chain: list[int] = []
    for i, start_y in enumerate(line_ys):
        if start_y < 18:
            continue
        for j in range(i + 1, len(line_ys)):
            step0 = line_ys[j] - start_y
            if not (38 <= step0 <= 66):
                continue
            chain = [start_y, line_ys[j]]
            for ny in line_ys[j + 1 :]:
                gap = ny - chain[-1]
                if abs(gap - step0) <= 9 and 38 <= gap <= 66:
                    chain.append(ny)
            if len(chain) > len(best_chain) or (len(chain) == len(best_chain) and chain[0] > best_chain[0]):
                best_chain = chain

    if best_chain:
        top_cut = max(3, best_chain[0] - 3)
        ink_above = int(np.count_nonzero(rough_ink[2:top_cut, 20:-20]))
        if len(best_chain) >= 5:
            best_chain = best_chain[:4] if ink_above >= 180 else best_chain[1:5]
        elif len(best_chain) == 4 and best_chain[0] < 36 and ink_above < 180:
            step = best_chain[3] - best_chain[2]
            best_chain = [best_chain[1], best_chain[2], best_chain[3], min(h - 2, best_chain[3] + step)]

    if len(best_chain) == 4:
        return best_chain[0], best_chain[1], best_chain[2], best_chain[3]
    if len(best_chain) == 3:
        step = int(round((best_chain[2] - best_chain[0]) / 2.0))
        return best_chain[0], best_chain[1], best_chain[2], min(h - 2, best_chain[2] + step)
    return (64, 106, 149, 191) if h <= 225 else (76, 127, 177, 228)


def _clean_outlier_specks(mask: np.ndarray) -> np.ndarray:
    total_ink = int(np.count_nonzero(mask))
    if total_ink == 0:
        return mask
    clustered = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 25)))
    nl, labels, _, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)
    if nl <= 2:
        return mask
    out = np.zeros_like(mask)
    for idx in range(1, nl):
        if int(np.count_nonzero(mask[labels == idx])) >= max(20, int(0.06 * total_ink)):
            out[labels == idx] = mask[labels == idx]
    return out


def _tight_crop_clean(
    mask: np.ndarray,
    min_ink: int = 40,
    check_strike: bool = True,
) -> tuple[np.ndarray | None, str | None]:
    cleaned = _clean_outlier_specks(mask)
    if int(np.count_nonzero(cleaned)) < min_ink:
        return None, None

    ys, xs = np.nonzero(cleaned)
    crop = cleaned[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    ch, cw = crop.shape
    if ch < 15 or cw < 16:
        return None, None

    if float(np.count_nonzero(crop)) / float(ch * cw) > 0.62:
        return None, "bỏ ô bị tô đè/mực đặc"

    if check_strike and cw >= 42:
        mid = crop[int(ch * 0.22) : int(ch * 0.78), :]
        strike_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(34, int(cw * 0.72)), 1))
        if int(np.count_nonzero(cv2.morphologyEx(mid, cv2.MORPH_OPEN, strike_k))) > 0:
            return None, "bỏ ô có vết gạch xoá"

    return crop, None


def extract_header_fields(hdr: np.ndarray | None) -> HeaderFields:
    if hdr is None or hdr.size == 0:
        return HeaderFields(fields={}, widths={}, notes=["không có ảnh vùng thông tin đầu trang"])

    h, _ = hdr.shape[:2]
    bw = cv2.adaptiveThreshold(
        cv2.GaussianBlur(hdr, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 16
    )
    lh_long = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (220, 1)))
    lv_long = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 100)))

    lh_dil = cv2.dilate(lh_long, np.ones((3, 3), dtype=np.uint8))
    above, below = np.zeros_like(bw), np.zeros_like(bw)
    above[4:, :] = bw[:-4, :]
    below[:-4, :] = bw[4:, :]
    erase_h = (lh_dil > 0) & (~((above > 0) & (below > 0)))
    erase_v = cv2.dilate(lv_long, np.ones((3, 3), dtype=np.uint8)) > 0

    clean = bw.copy()
    clean[erase_h | erase_v] = 0
    clean[:2, :] = 0
    clean[:, :4] = 0
    clean[:, -4:] = 0

    b0, b1, b2, _ = _detect_baselines(lh_long, clean, h)
    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
    bands = [np.zeros_like(clean) for _ in range(4)]
    cuts = [b0 + 8, b1 + 8, b2 + 8]

    for idx in range(1, num_l):
        if int(stats[idx, cv2.CC_STAT_AREA]) < 10:
            continue
        cy = float(centroids[idx, 1])
        if b0 >= 48 and int(stats[idx, cv2.CC_STAT_TOP]) < 14 and cy < 22:
            continue
        b_idx = 0 if cy < cuts[0] else (1 if cy < cuts[1] else (2 if cy < cuts[2] else 3))
        bands[b_idx][labels == idx] = 255

    fields: dict[str, np.ndarray] = {}
    widths: dict[str, int] = {}
    notes: list[str] = []

    name_crop, nt = _tight_crop_clean(bands[0], min_ink=65, check_strike=True)
    if nt:
        notes.append(f"họ tên: {nt}")
    if name_crop is not None:
        nh, _ = name_crop.shape
        merged = cv2.dilate(name_crop, cv2.getStructuringElement(cv2.MORPH_RECT, (18, max(16, nh // 2))))
        nl, _, wstats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        raw_boxes: list[tuple[int, int, np.ndarray | None, str | None]] = []
        for wi in range(1, nl):
            wx, ww = int(wstats[wi, cv2.CC_STAT_LEFT]), int(wstats[wi, cv2.CC_STAT_WIDTH])
            if ww < 18:
                continue
            xs_sub = np.nonzero(name_crop[:, wx : wx + ww])[1]
            if xs_sub.size == 0:
                continue
            tx0, tx1 = wx + int(xs_sub.min()), wx + int(xs_sub.max()) + 1
            w_crop, w_note = _tight_crop_clean(name_crop[:, tx0:tx1], min_ink=28, check_strike=True)
            raw_boxes.append((tx0, tx1, w_crop, w_note))
        raw_boxes.sort(key=lambda t: t[0])

        kept_boxes: list[tuple[int, int, np.ndarray]] = []
        prev_gaps: list[int] = []
        clean_mask_line = name_crop.copy()
        for tx0, tx1, w_crop, w_note in raw_boxes:
            if w_crop is None:
                if w_note:
                    clean_mask_line[:, tx0:tx1] = 0
                    notes.append("đã lọc bỏ cụm gạch xoá trên dòng họ tên")
                continue
            if kept_boxes:
                gap = tx0 - kept_boxes[-1][1]
                ref_gap = max(prev_gaps) if prev_gaps else 24
                if gap > 56 and tx0 > 275 and len(kept_boxes) >= 2 and gap > 1.85 * ref_gap:
                    clean_mask_line[:, tx0:] = 0
                    notes.append("đã tách bỏ cụm ghi thêm cuối dòng họ tên")
                    break
                prev_gaps.append(gap)
            kept_boxes.append((tx0, tx1, w_crop))

        if kept_boxes:
            trimmed_name, _ = _tight_crop_clean(clean_mask_line[:, : kept_boxes[-1][1]], min_ink=65, check_strike=False)
            if trimmed_name is not None:
                name_crop = trimmed_name

        fields["name"] = name_crop
        widths["name"] = int(name_crop.shape[1])
        if 2 <= len(kept_boxes) <= 6:
            fields["name_first"] = kept_boxes[0][2]
            widths["name_first"] = int(kept_boxes[0][2].shape[1])
            fields["name_last"] = kept_boxes[-1][2]
            widths["name_last"] = int(kept_boxes[-1][2].shape[1])

    dob_crop, nt_dob = _tight_crop_clean(bands[1], min_ink=50, check_strike=True)
    if nt_dob:
        notes.append(f"ngày sinh: {nt_dob}")
    if dob_crop is not None:
        fields["dob"] = dob_crop
        widths["dob"] = int(dob_crop.shape[1])
        dw = dob_crop.shape[1]
        if dw >= 105:
            yr_crop, _ = _tight_crop_clean(dob_crop[:, int(dw * 0.58) :], min_ink=25, check_strike=False)
            if yr_crop is not None:
                fields["dob_year"] = yr_crop
                widths["dob_year"] = int(yr_crop.shape[1])

    sig_crop, _ = _tight_crop_clean(bands[3], min_ink=35, check_strike=False)
    if sig_crop is not None:
        fields["sig"] = sig_crop
        widths["sig"] = int(sig_crop.shape[1])

    return HeaderFields(fields=fields, widths=widths, notes=notes)


def normalize_strip(crop_bw: np.ndarray, out_h: int = STRIP_H, out_w: int = STRIP_W, pad: int = 8) -> np.ndarray:
    ch, cw = crop_bw.shape[:2]
    scale = min((out_h - 2 * pad) / float(max(ch, 1)), (out_w - 2 * pad) / float(max(cw, 1)), 1.6)
    nh, nw = max(1, int(round(ch * scale))), max(1, int(round(cw * scale)))
    resized = cv2.resize(crop_bw, (nw, nh), interpolation=(cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR))
    bw = ((resized > 80) * 255).astype(np.uint8)
    canvas = np.zeros((out_h, out_w), dtype=np.uint8)
    y0, x0 = (out_h - nh) // 2, (out_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = bw
    return canvas


# ==================== 2. ĐỐI SÁNH ĐÀN HỒI THEO CỘT & CHẤM z_hoten ====================

@dataclass
class EncodedStrip:
    emb: np.ndarray
    grid_tok: np.ndarray
    ink_mask: np.ndarray
    width: int


@dataclass(frozen=True)
class HeaderSetResult:
    score: float
    deviant_session: str
    lowest_pair: tuple[str, str]
    lowest_pair_score: float
    pairs: list[tuple[str, str, float]]


@dataclass
class HeaderClassResult:
    results_by_sv: dict[str, HeaderSetResult]
    decision: ClassDecision
    notes_by_sv: dict[str, list[str]]


def _encode_all_headers(
    header_fields_list: list[HeaderFields],
    weights: LoadedWeights,
    cfg: Config,
) -> list[dict[str, EncodedStrip]]:
    items_meta: list[tuple[int, str, int, np.ndarray]] = []
    for ex_idx, hf in enumerate(header_fields_list):
        for slot, crop in hf.fields.items():
            items_meta.append((ex_idx, slot, hf.widths[slot], normalize_strip(crop, STRIP_H, STRIP_W)))

    out: list[dict[str, EncodedStrip]] = [{} for _ in header_fields_list]
    if not items_meta:
        return out

    canvases = np.stack([t[3] for t in items_meta], axis=0)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if weights.device.type == "cuda" else nullcontext()
    embs_all, toks_all = [], []
    with torch.no_grad():
        for start in range(0, len(canvases), 64):
            x = bw_batch_to_tensor(
                canvases[start : start + 64], cfg.features.imagenet_mean, cfg.features.imagenet_std, weights.device
            )
            with amp_ctx:
                eb, tb = weights.net.forward_with_tokens(x)
            embs_all.append(eb.float().cpu().numpy())
            toks_all.append(tb.float().cpu().numpy())

    embs_np = np.concatenate(embs_all, axis=0)
    toks_np = np.concatenate(toks_all, axis=0)
    for k, (ex_idx, slot, raw_w, canvas) in enumerate(items_meta):
        gtok = toks_np[k].reshape(GRID_H, GRID_W, -1)
        gtok = gtok / np.maximum(np.linalg.norm(gtok, axis=-1, keepdims=True), 1e-6)
        ink_frac = cv2.resize((canvas > 0).astype(np.float32), (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)
        mask = (ink_frac * 256.0) >= 8.0
        if not np.any(mask):
            mask[GRID_H // 2, GRID_W // 2] = True
        out[ex_idx][slot] = EncodedStrip(emb=embs_np[k], grid_tok=gtok.astype(np.float32), ink_mask=mask, width=raw_w)
    return out


def _aligned_strip_similarity(a: EncodedStrip, b: EncodedStrip) -> float:
    cos_global = float(np.dot(a.emb, b.emb))
    sim_mat = (a.grid_tok.reshape(GRID_H * GRID_W, -1) @ b.grid_tok.reshape(GRID_H * GRID_W, -1).T).reshape(
        GRID_H, GRID_W, GRID_H, GRID_W
    )
    rs_a, cs_a = np.nonzero(a.ink_mask)
    ab_vals = [
        float(sim_mat[int(r), int(c), max(0, int(r) - 1) : min(GRID_H, int(r) + 2), max(0, int(c) - 1) : min(GRID_W, int(c) + 2)].max())
        for r, c in zip(rs_a, cs_a)
    ]
    rs_b, cs_b = np.nonzero(b.ink_mask)
    ba_vals = [
        float(sim_mat[max(0, int(r) - 1) : min(GRID_H, int(r) + 2), max(0, int(c) - 1) : min(GRID_W, int(c) + 2), int(r), int(c)].max())
        for r, c in zip(rs_b, cs_b)
    ]
    sim_ab = float(np.mean(ab_vals)) if ab_vals else cos_global
    sim_ba = float(np.mean(ba_vals)) if ba_vals else cos_global
    return 0.5 * cos_global + 0.25 * (sim_ab + sim_ba)


def score_class_headers(
    exams: list[Exam],
    h1_weights: list[LoadedWeights],
    half_split: dict[str, str] | None,
    cfg: Config,
) -> HeaderClassResult:
    router = ModelRouter("H1", h1_weights, half_split=half_split)
    hfields = [extract_header_fields(ex.header) for ex in exams]
    encoded_by_w = {w_key: _encode_all_headers(hfields, w_obj, cfg) for w_key, w_obj in router.all_weights.items()}

    slot_mats: dict[tuple[str, str], tuple[dict[int, int], list[int], np.ndarray]] = {}
    for w_key, enc_list in encoded_by_w.items():
        for slot, _, _ in SLOT_SPECS:
            v_idx = [i for i, d in enumerate(enc_list) if slot in d]
            m = len(v_idx)
            mat = np.eye(m, dtype=np.float64)
            for u in range(m):
                for v in range(u + 1, m):
                    s = _aligned_strip_similarity(enc_list[v_idx[u]][slot], enc_list[v_idx[v]][slot])
                    mat[u, v] = mat[v, u] = s
            slot_mats[(w_key, slot)] = ({ex_i: pos for pos, ex_i in enumerate(v_idx)}, v_idx, mat)

    by_sv: dict[str, list[int]] = {}
    notes_by_sv: dict[str, list[str]] = {}
    for idx, ex in enumerate(exams):
        by_sv.setdefault(ex.ref.mssv, []).append(idx)
        for nt in hfields[idx].notes:
            notes_by_sv.setdefault(ex.ref.mssv, []).append(f"{ex.ref.session} ({nt})")

    results_by_sv: dict[str, HeaderSetResult] = {}
    fake_sr_for_decision: dict[str, SetResult] = {}

    for mssv, ex_indices in sorted(by_sv.items()):
        if len(ex_indices) < 2:
            continue
        excl = frozenset(ex_indices)
        w_key = router.select_key(mssv)
        enc_list = encoded_by_w[w_key]
        m = len(ex_indices)
        pair_map: dict[tuple[int, int], float] = {}
        pairs_list: list[tuple[str, str, float]] = []
        lowest_sc = float("inf")
        lowest_pair = ("", "")

        for a in range(m):
            for b in range(a + 1, m):
                ia, ib = ex_indices[a], ex_indices[b]
                di, dj = enc_list[ia], enc_list[ib]
                total_w, weighted_sum = 0.0, 0.0
                for slot, weight, max_w_ratio in SLOT_SPECS:
                    if slot not in di or slot not in dj:
                        continue
                    wi, wj = di[slot].width, dj[slot].width
                    if max(wi, wj) / float(max(min(wi, wj), 1)) > max_w_ratio:
                        continue
                    pos_map, v_idx, mat = slot_mats[(w_key, slot)]
                    pi, pj = pos_map[ia], pos_map[ib]
                    bg_pos = [
                        pos
                        for pos, ex_k in enumerate(v_idx)
                        if ex_k not in excl and exams[ex_k].ref.mssv != mssv
                    ]
                    if len(bg_pos) < 5:
                        continue
                    raw_ij = mat[pi, pj]
                    bg_i, bg_j = mat[pi, bg_pos], mat[pj, bg_pos]
                    snorm = 0.5 * (
                        (raw_ij - float(np.mean(bg_i))) / (float(np.std(bg_i)) + 1e-6)
                        + (raw_ij - float(np.mean(bg_j))) / (float(np.std(bg_j)) + 1e-6)
                    )
                    weighted_sum += weight * snorm
                    total_w += weight

                if total_w >= 1.1:
                    sc = weighted_sum / total_w
                    pair_map[(a, b)] = pair_map[(b, a)] = sc
                    sa, sb = exams[ia].ref.session, exams[ib].ref.session
                    pairs_list.append((sa, sb, sc))
                    if sc < lowest_sc:
                        lowest_sc, lowest_pair = sc, (sa, sb)

        if not pairs_list:
            notes_by_sv.setdefault(mssv, []).append("không đủ trường thông tin đầu trang chung để đối chiếu")
            continue

        loo_vals = [
            (float(np.mean([pair_map[(a, b)] for b in range(m) if b != a and (a, b) in pair_map])), ex_indices[a])
            for a in range(m)
            if any(b != a and (a, b) in pair_map for b in range(m))
        ]
        if not loo_vals:
            continue
        min_score, dev_idx = min(loo_vals, key=lambda t: t[0])
        dev_sess = exams[dev_idx].ref.session
        results_by_sv[mssv] = HeaderSetResult(min_score, dev_sess, lowest_pair, lowest_sc, pairs_list)
        fake_sr_for_decision[mssv] = SetResult(min_score, dev_sess, dev_idx, lowest_pair, lowest_sc, pairs_list)

    return HeaderClassResult(
        results_by_sv=results_by_sv,
        decision=compute_class_decision(fake_sr_for_decision, cfg.scoring),
        notes_by_sv=notes_by_sv,
    )
