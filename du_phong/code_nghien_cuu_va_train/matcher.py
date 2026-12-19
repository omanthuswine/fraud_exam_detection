from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from thiho.config import Config
from thiho.data.class_folder import scan_class
from thiho.header.fields import STRIP_H, STRIP_W, HeaderFields, extract_header_fields, normalize_strip
from thiho.model.checkpoint import LoadedWeights, save_checkpoint
from thiho.model.network import CosFaceHead, WriterNet, bw_batch_to_tensor
from thiho.model.registry import MODEL_REGISTRY
from thiho.preprocess.exam import Exam, load_exams
from thiho.scoring.decision import ClassDecision, compute_class_decision
from thiho.scoring.routing import ModelRouter
from thiho.scoring.set_score import SetResult
from thiho.training.trainer import assert_cuda_available

GRID_H = STRIP_H // 16   # 6
GRID_W = STRIP_W // 16   # 16

SLOT_SPECS: tuple[tuple[str, float, float], ...] = (
    # (slot_name, weight, max_width_ratio)
    ("name", 1.0, 1.38),
    ("name_first", 0.6, 1.45),
    ("name_last", 0.7, 1.45),
    ("dob", 0.8, 1.35),
    ("dob_year", 0.5, 1.45),
    ("sig", 1.0, 2.20),
)


class StripBatchSampler:
    """Bộ lấy mẫu dải chữ ngắn (96x256) từ trang CVL + trang bài làm & ô thông tin của nửa lớp được học."""

    def __init__(
        self,
        full_pages: list[tuple[str, np.ndarray]],
        header_strips: list[tuple[str, np.ndarray]],
        seed: int = 0,
    ) -> None:
        self.pages_by_writer: dict[str, list[np.ndarray]] = {}
        self.strips_by_writer: dict[str, list[np.ndarray]] = {}

        for lbl, pg in full_pages:
            self.pages_by_writer.setdefault(lbl, []).append(pg)
        for lbl, st in header_strips:
            self.strips_by_writer.setdefault(lbl, []).append(st)

        all_w = sorted(set(self.pages_by_writer) | set(self.strips_by_writer))
        self.writers = all_w
        self.rng = np.random.default_rng(seed)
        self._morph_k = np.ones((2, 2), dtype=np.uint8)

    @property
    def num_writers(self) -> int:
        return len(self.writers)

    def _crop_from_page(self, page: np.ndarray) -> np.ndarray:
        ph, pw = page.shape[:2]
        ch = int(self.rng.integers(40, 78))
        cw = int(self.rng.integers(75, 360))
        if ph < ch or pw < cw:
            page = np.pad(
                page,
                ((0, max(0, ch - ph)), (0, max(0, cw - pw))),
                mode="constant",
                constant_values=0,
            )
            ph, pw = page.shape[:2]

        best = None
        best_ink = -1.0
        area = float(ch * cw)
        for _ in range(12):
            ry = int(self.rng.integers(0, ph - ch + 1))
            rx = int(self.rng.integers(0, pw - cw + 1))
            sub = page[ry : ry + ch, rx : rx + cw]
            ink = float(np.count_nonzero(sub)) / area
            if ink >= 0.035:
                best = sub
                break
            if ink > best_ink:
                best_ink = ink
                best = sub

        assert best is not None
        if np.any(best > 0):
            ys, xs = np.nonzero(best)
            best = best[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        return normalize_strip(best, STRIP_H, STRIP_W)

    def _jitter_strip(self, strip_raw: np.ndarray) -> np.ndarray:
        h, w = strip_raw.shape[:2]
        s = float(self.rng.uniform(0.88, 1.14))
        nh = max(8, int(round(h * s)))
        nw = max(12, int(round(w * s)))
        resized = cv2.resize(strip_raw, (nw, nh), interpolation=cv2.INTER_LINEAR)
        bw = ((resized > 80) * 255).astype(np.uint8)
        return normalize_strip(bw, STRIP_H, STRIP_W)

    def next_batch(self, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
        ys = self.rng.integers(0, len(self.writers), size=batch_size)
        out = np.zeros((batch_size, STRIP_H, STRIP_W), dtype=np.uint8)

        for i, raw_y in enumerate(ys):
            w_name = self.writers[int(raw_y)]
            has_strips = w_name in self.strips_by_writer and len(self.strips_by_writer[w_name]) > 0
            has_pages = w_name in self.pages_by_writer and len(self.pages_by_writer[w_name]) > 0

            if has_strips and (not has_pages or float(self.rng.random()) < 0.55):
                s_list = self.strips_by_writer[w_name]
                raw = s_list[int(self.rng.integers(len(s_list)))]
                canvas = self._jitter_strip(raw)
            else:
                p_list = self.pages_by_writer[w_name]
                pg = p_list[int(self.rng.integers(len(p_list)))]
                canvas = self._crop_from_page(pg)

            u = float(self.rng.random())
            if u < 0.2:
                canvas = cv2.dilate(canvas, self._morph_k)
            elif u < 0.4:
                canvas = cv2.erode(canvas, self._morph_k)
            out[i] = canvas

        return out, ys.astype(np.int64)


def train_header_model(
    cvl_pages: list[tuple[str, np.ndarray]],
    class_dir: Path | str,
    learned_mssvs: list[str],
    half_name: str,
    out_pth: Path | str,
    cfg: Config,
    steps: int = 1500,
) -> dict[int, float]:
    device = assert_cuda_available()
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg.training.seed)
    torch.cuda.manual_seed_all(cfg.training.seed)

    learned_set = set(learned_mssvs)
    refs = [r for r in scan_class(class_dir) if r.mssv in learned_set]
    exams = load_exams(refs, cfg, exam_cache_dir=".cache/exams")

    full_pages = list(cvl_pages)
    header_strips: list[tuple[str, np.ndarray]] = []
    for ex in exams:
        lbl = f"lop_{ex.ref.mssv}"
        for pg in ex.pages:
            full_pages.append((lbl, pg))
        hf = extract_header_fields(ex.header)
        for crop in hf.fields.values():
            header_strips.append((lbl, crop))

    sampler = StripBatchSampler(full_pages=full_pages, header_strips=header_strips, seed=cfg.training.seed)
    spec = MODEL_REGISTRY["H1"]

    net = WriterNet(
        backbone=spec.backbone,
        emb_dim=cfg.features.emb_dim,
        pretrained=True,
        token_layer=spec.token_layer,
    )
    head = CosFaceHead(
        num_classes=sampler.num_writers,
        emb_dim=cfg.features.emb_dim,
        s=cfg.training.cosface_s,
        m=cfg.training.cosface_m,
    )
    net.to(device).train()
    head.to(device).train()

    opt = torch.optim.AdamW(
        [
            {"params": net.body.parameters(), "lr": cfg.training.lr_body},
            {"params": [*net.proj.parameters(), *head.parameters()], "lr": cfg.training.lr_head},
        ],
        weight_decay=cfg.training.weight_decay,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[cfg.training.lr_body, cfg.training.lr_head],
        total_steps=steps,
        pct_start=cfg.training.pct_start,
    )
    scaler = torch.amp.GradScaler("cuda")

    run_loss = 0.0
    logged: dict[int, float] = {}
    for step in range(steps):
        batch_bw, batch_y = sampler.next_batch(cfg.training.batch_size)
        x = bw_batch_to_tensor(batch_bw, cfg.features.imagenet_mean, cfg.features.imagenet_std, device)
        targets = torch.from_numpy(batch_y).to(device=device, dtype=torch.long)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            emb = net.embed(x)
            loss = head(emb, targets)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

        lv = float(loss.detach().item())
        run_loss = lv if step == 0 else (0.98 * run_loss + 0.02 * lv)
        if step in {0, 300, 600, 900, 1200, steps - 1}:
            logged[step] = round(run_loss, 3)
            print(f"[{Path(out_pth).stem}] bước {step:4d}/{steps}: loss={run_loss:.3f}", flush=True)

    manifest = {
        "ten": Path(out_pth).stem,
        "mo_hinh": "H1",
        "backbone": spec.backbone,
        "tang_token": spec.token_layer,
        "emb_dim": cfg.features.emb_dim,
        " strip_size": [STRIP_H, STRIP_W],
        "du_lieu": {
            "cvl": {"so_nguoi": len({l for l, _ in cvl_pages}), "so_trang": len(cvl_pages)},
            "lop": {
                "cach_chia": "half",
                "nua_da_hoc": half_name,
                "mssv_da_hoc": sorted(learned_mssvs),
                "so_manh_header": len(header_strips),
            },
        },
        "cong_thuc": {"steps": steps, "batch": cfg.training.batch_size, "seed": cfg.training.seed},
        "loss_cuoi": round(run_loss, 3),
        "nguon": "nhánh H1 so khớp thông tin đầu trang (96x256)",
    }
    save_checkpoint(net, out_pth, manifest)
    return logged


@dataclass
class EncodedStrip:
    emb: np.ndarray        # (512,)
    grid_tok: np.ndarray   # (6, 16, 384) chuẩn hoá L2
    ink_mask: np.ndarray   # (6, 16) bool
    width: int


def _encode_all_headers(
    header_fields_list: list[HeaderFields],
    weights: LoadedWeights,
    cfg: Config,
) -> list[dict[str, EncodedStrip]]:
    items_meta: list[tuple[int, str, int, np.ndarray]] = []
    for ex_idx, hf in enumerate(header_fields_list):
        for slot, crop in hf.fields.items():
            canvas = normalize_strip(crop, STRIP_H, STRIP_W)
            items_meta.append((ex_idx, slot, hf.widths[slot], canvas))

    out: list[dict[str, EncodedStrip]] = [{} for _ in header_fields_list]
    if not items_meta:
        return out

    canvases = np.stack([t[3] for t in items_meta], axis=0)
    use_amp = weights.device.type == "cuda"
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()

    embs_all: list[np.ndarray] = []
    toks_all: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(canvases), 64):
            batch = canvases[start : start + 64]
            x = bw_batch_to_tensor(batch, cfg.features.imagenet_mean, cfg.features.imagenet_std, weights.device)
            with amp_ctx:
                emb_b, tok_b = weights.net.forward_with_tokens(x)
            embs_all.append(emb_b.float().cpu().numpy())
            toks_all.append(tok_b.float().cpu().numpy())

    embs_np = np.concatenate(embs_all, axis=0)
    toks_np = np.concatenate(toks_all, axis=0)

    for k, (ex_idx, slot, raw_w, canvas) in enumerate(items_meta):
        gtok = toks_np[k].reshape(GRID_H, GRID_W, -1)
        gnorms = np.linalg.norm(gtok, axis=-1, keepdims=True)
        gtok = gtok / np.maximum(gnorms, 1e-6)

        ink_frac = cv2.resize((canvas > 0).astype(np.float32), (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)
        mask = (ink_frac * 256.0) >= 8.0
        if not np.any(mask):
            mask[GRID_H // 2, GRID_W // 2] = True

        out[ex_idx][slot] = EncodedStrip(
            emb=embs_np[k],
            grid_tok=gtok.astype(np.float32),
            ink_mask=mask,
            width=raw_w,
        )
    return out


def _aligned_strip_similarity(a: EncodedStrip, b: EncodedStrip) -> float:
    cos_global = float(np.dot(a.emb, b.emb))

    # So khớp không gian đàn hồi +-1 ô (tương đương +-16px) cho từng vị trí cùng nội dung
    # sim4d[r1, c1, r2, c2] = dot(a[r1,c1], b[r2,c2])
    a_flat = a.grid_tok.reshape(GRID_H * GRID_W, -1)
    b_flat = b.grid_tok.reshape(GRID_H * GRID_W, -1)
    sim_mat = (a_flat @ b_flat.T).reshape(GRID_H, GRID_W, GRID_H, GRID_W)

    ab_vals: list[float] = []
    rs_a, cs_a = np.nonzero(a.ink_mask)
    for r, c in zip(rs_a, cs_a):
        r0, r1 = max(0, int(r) - 1), min(GRID_H, int(r) + 2)
        c0, c1 = max(0, int(c) - 1), min(GRID_W, int(c) + 2)
        ab_vals.append(float(sim_mat[int(r), int(c), r0:r1, c0:c1].max()))

    ba_vals: list[float] = []
    rs_b, cs_b = np.nonzero(b.ink_mask)
    for r, c in zip(rs_b, cs_b):
        r0, r1 = max(0, int(r) - 1), min(GRID_H, int(r) + 2)
        c0, c1 = max(0, int(c) - 1), min(GRID_W, int(c) + 2)
        ba_vals.append(float(sim_mat[r0:r1, c0:c1, int(r), int(c)].max()))

    sim_ab = float(np.mean(ab_vals)) if ab_vals else cos_global
    sim_ba = float(np.mean(ba_vals)) if ba_vals else cos_global
    cos_spatial = 0.5 * (sim_ab + sim_ba)
    return 0.5 * cos_global + 0.5 * cos_spatial


def _precompute_slot_matrix(encoded_by_exam: list[dict[str, EncodedStrip]], slot: str) -> tuple[list[int], np.ndarray]:
    valid_idx = [i for i, d in enumerate(encoded_by_exam) if slot in d]
    m = len(valid_idx)
    mat = np.zeros((m, m), dtype=np.float64)
    for u in range(m):
        ea = encoded_by_exam[valid_idx[u]][slot]
        mat[u, u] = 1.0
        for v in range(u + 1, m):
            eb = encoded_by_exam[valid_idx[v]][slot]
            s = _aligned_strip_similarity(ea, eb)
            mat[u, v] = s
            mat[v, u] = s
    return valid_idx, mat


class HeaderPairScorer:
    def __init__(
        self,
        exams: list[Exam],
        encoded_by_weight: dict[str, list[dict[str, EncodedStrip]]],
        router: ModelRouter,
    ) -> None:
        self.exams = exams
        self.encoded_by_weight = encoded_by_weight
        self.router = router
        self._slot_mats: dict[tuple[str, str], tuple[dict[int, int], list[int], np.ndarray]] = {}

        for w_key, enc_list in encoded_by_weight.items():
            for slot, _, _ in SLOT_SPECS:
                v_idx, mat = _precompute_slot_matrix(enc_list, slot)
                pos_map = {ex_i: pos for pos, ex_i in enumerate(v_idx)}
                self._slot_mats[(w_key, slot)] = (pos_map, v_idx, mat)

    def score_pair(
        self,
        i: int,
        j: int,
        claimed_mssv: str,
        exclude_set: frozenset[int] | None = None,
    ) -> tuple[float | None, list[str]]:
        w_key = self.router.select_key(claimed_mssv)
        enc_list = self.encoded_by_weight[w_key]
        di, dj = enc_list[i], enc_list[j]

        total_w = 0.0
        weighted_sum = 0.0
        matched_slots: list[str] = []

        for slot, weight, max_w_ratio in SLOT_SPECS:
            if slot not in di or slot not in dj:
                continue
            wi, wj = di[slot].width, dj[slot].width
            ratio = max(wi, wj) / float(max(min(wi, wj), 1))
            if ratio > max_w_ratio:
                continue

            pos_map, v_idx, mat = self._slot_mats[(w_key, slot)]
            pi, pj = pos_map[i], pos_map[j]
            raw_ij = mat[pi, pj]

            # s-norm đối xứng trên các bài nền (loại chủ bộ và loại các bài trong bộ đang xét)
            bg_positions = [
                pos
                for pos, ex_k in enumerate(v_idx)
                if ex_k != i
                and ex_k != j
                and self.exams[ex_k].ref.mssv != claimed_mssv
                and (exclude_set is None or ex_k not in exclude_set)
            ]
            if len(bg_positions) < 5:
                continue

            bg_i = mat[pi, bg_positions]
            bg_j = mat[pj, bg_positions]
            zi = (raw_ij - float(np.mean(bg_i))) / (float(np.std(bg_i)) + 1e-6)
            zj = (raw_ij - float(np.mean(bg_j))) / (float(np.std(bg_j)) + 1e-6)
            snorm = 0.5 * (zi + zj)

            weighted_sum += weight * snorm
            total_w += weight
            matched_slots.append(slot)

        if total_w < 1.1:
            return None, matched_slots
        return weighted_sum / total_w, matched_slots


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


def score_class_headers(
    exams: list[Exam],
    h1_weights: list[LoadedWeights],
    half_split: dict[str, str] | None,
    cfg: Config,
) -> HeaderClassResult:
    router = ModelRouter("H1", h1_weights, half_split=half_split)
    hfields = [extract_header_fields(ex.header) for ex in exams]
    encoded_by_w = {
        w_key: _encode_all_headers(hfields, w_obj, cfg)
        for w_key, w_obj in router.all_weights.items()
    }
    scorer = HeaderPairScorer(exams=exams, encoded_by_weight=encoded_by_w, router=router)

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
        m = len(ex_indices)
        pair_map: dict[tuple[int, int], float] = {}
        pairs_list: list[tuple[str, str, float]] = []
        lowest_sc = float("inf")
        lowest_pair = ("", "")

        for a in range(m):
            for b in range(a + 1, m):
                ia, ib = ex_indices[a], ex_indices[b]
                sc, _ = scorer.score_pair(ia, ib, mssv, exclude_set=excl)
                if sc is not None:
                    pair_map[(a, b)] = sc
                    pair_map[(b, a)] = sc
                    sa, sb = exams[ia].ref.session, exams[ib].ref.session
                    pairs_list.append((sa, sb, sc))
                    if sc < lowest_sc:
                        lowest_sc = sc
                        lowest_pair = (sa, sb)

        if not pairs_list:
            notes_by_sv.setdefault(mssv, []).append("không đủ trường thông tin đầu trang chung để đối chiếu")
            continue

        loo_vals: list[tuple[float, int]] = []
        for a in range(m):
            rels = [pair_map[(a, b)] for b in range(m) if b != a and (a, b) in pair_map]
            if rels:
                loo_vals.append((float(np.mean(rels)), ex_indices[a]))

        if not loo_vals:
            continue

        min_score, dev_idx = min(loo_vals, key=lambda t: t[0])
        dev_sess = exams[dev_idx].ref.session
        h_res = HeaderSetResult(
            score=min_score,
            deviant_session=dev_sess,
            lowest_pair=lowest_pair,
            lowest_pair_score=lowest_sc,
            pairs=pairs_list,
        )
        results_by_sv[mssv] = h_res
        fake_sr_for_decision[mssv] = SetResult(
            score=min_score,
            deviant_session=dev_sess,
            deviant_exam_idx=dev_idx,
            lowest_pair=lowest_pair,
            lowest_pair_score=lowest_sc,
            pairs=pairs_list,
        )

    dec = compute_class_decision(fake_sr_for_decision, cfg.scoring)
    return HeaderClassResult(results_by_sv=results_by_sv, decision=dec, notes_by_sv=notes_by_sv)


def evaluate_same_content_benchmark(
    exams: list[Exam],
    h1_weights: list[LoadedWeights],
    half_split: dict[str, str],
    cfg: Config,
) -> dict[str, dict[str, float]]:
    """
    Bộ test khách quan 100% CÙNG NỘI DUNG CHỮ (không lộ tên):
    1) Cùng Họ (Nguyễn vs Nguyễn, Bùi vs Bùi, Lê vs Lê, Hoàng vs Hoàng, Vũ, Trần, Phan, Ngô)
    2) Cùng Năm sinh 2006 (các SV khoá 24 cùng viết '2006')
    """
    router = ModelRouter("H1", h1_weights, half_split=half_split)
    hfields = [extract_header_fields(ex.header) for ex in exams]
    encoded_by_w = {
        w_key: _encode_all_headers(hfields, w_obj, cfg)
        for w_key, w_obj in router.all_weights.items()
    }

    surnames: list[str] = []
    for ex in exams:
        _, raw_name = ex.ref.student.split("_", 1)
        words = re.findall(r"[A-Z][a-z]*", raw_name)
        surnames.append(words[0] if words else "")

    unambiguous_surnames = {"Nguyen", "Bui", "Le", "Hoang", "Vu", "Tran", "Phan", "Ngo"}
    metrics_out: dict[str, dict[str, float]] = {}

    # Bỏ bài buoi8 nghi vấn của 24020607 khỏi tập cặp 'thật' để tránh nhiễu nhãn giả
    def _is_suspect_exam(idx: int) -> bool:
        return exams[idx].ref.mssv == "24020607" and exams[idx].ref.session == "buoi8"

    for task_name, slot in (("cung_ho_viet_tay", "name_first"), ("cung_nam_sinh_2006", "dob_year")):
        y_true: list[int] = []
        sims: list[float] = []
        n = len(exams)

        for i in range(n):
            if _is_suspect_exam(i):
                continue
            sv_i = exams[i].ref.mssv
            w_key = router.select_key(sv_i)
            enc_list = encoded_by_w[w_key]
            if slot not in enc_list[i]:
                continue

            if slot == "name_first" and surnames[i] not in unambiguous_surnames:
                continue
            if slot == "dob_year" and not sv_i.startswith("2402"):
                continue

            for j in range(i + 1, n):
                if _is_suspect_exam(j):
                    continue
                if slot not in enc_list[j]:
                    continue
                sv_j = exams[j].ref.mssv

                if slot == "name_first" and surnames[j] != surnames[i]:
                    continue
                if slot == "dob_year" and not sv_j.startswith("2402"):
                    continue

                # Cặp thật: cùng SV khác buổi; Cặp giả: khác SV nhưng CÙNG ĐÚNG MẶT CHỮ ĐÓ!
                is_impostor = 1 if sv_i != sv_j else 0
                raw_sim = _aligned_strip_similarity(enc_list[i][slot], enc_list[j][slot])
                y_true.append(is_impostor)
                sims.append(raw_sim)

        y_arr = np.array(y_true, dtype=np.int32)
        s_arr = np.array(sims, dtype=np.float64)
        g_sims = np.sort(s_arr[y_arr == 0])   # thật có similarity cao
        f_sims = s_arr[y_arr == 1]            # giả có similarity thấp

        auroc = float(roc_auc_score(y_arr, -s_arr))
        # Recall tại FPR = 5% và FPR = 10%
        th_5 = float(np.percentile(g_sims, 5.0))
        th_10 = float(np.percentile(g_sims, 10.0))
        tpr_5 = 100.0 * float(np.mean(f_sims < th_5))
        tpr_10 = 100.0 * float(np.mean(f_sims < th_10))

        metrics_out[task_name] = {
            "n_genuine_pairs": int(np.sum(y_arr == 0)),
            "n_impostor_pairs": int(np.sum(y_arr == 1)),
            "auroc": round(auroc, 4),
            "tpr_at_fpr5_pct": round(tpr_5, 1),
            "tpr_at_fpr10_pct": round(tpr_10, 1),
        }

    return metrics_out
