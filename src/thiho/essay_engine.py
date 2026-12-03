"""Nhánh 1 (Tự luận): Mạng ConvNeXt, nạp trọng số, trích đặc trưng VLAD, E-SVM, LOO, z-score & hợp nhất kết luận."""

from __future__ import annotations

from contextlib import nullcontext
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import SVC
import timm
import torch
from torch import nn
import torch.nn.functional as F

from thiho.config import Config, FeaturesConfig, ScoringConfig
from thiho.preprocess import (
    STATUS_LOW_TEXT,
    STATUS_ONLY_ONE,
    STATUS_TESTABLE,
    Exam,
    ExamRef,
    compute_student_statuses,
    load_exams,
    scan_class,
)

if TYPE_CHECKING:
    from thiho.header_engine import HeaderClassResult, HeaderSetResult

VERDICT_FLAGGED = "CÓ THỂ THI HỘ"
VERDICT_CLEAN = "Không thi hộ"
VERDICT_TOO_SMALL = "Chưa đủ cỡ lớp"
LEVEL_CLEAR = "Rõ"
LEVEL_REVIEW = "Cần xem"


# ==================== 1. ĐĂNG KÝ MÔ HÌNH, MẠNG NƠ-RON & NẠP TRỌNG SỐ ====================

@dataclass(frozen=True)
class ModelSpec:
    name: str
    backbone: str
    token_layer: str
    split: str  # "none" | "half" | "fold4"
    role: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "M0": ModelSpec("M0", "convnext_tiny.fb_in1k", "stages[2]", "none", "tham_khao"),
    "M1": ModelSpec("M1", "convnext_tiny.fb_in1k", "stages[2]", "half", "quyet_dinh"),
    "M2": ModelSpec("M2", "convnext_tiny.fb_in1k", "stages[2]", "fold4", "quyet_dinh"),
    "R0": ModelSpec("R0", "resnet50.a1_in1k", "layer3", "none", "tham_khao"),
    "H1": ModelSpec("H1", "convnext_tiny.fb_in1k", "stages[2]", "half", "quyet_dinh_hoten"),
}


class WriterNet(nn.Module):
    def __init__(
        self,
        backbone: str = "convnext_tiny.fb_in1k",
        emb_dim: int = 512,
        pretrained: bool = False,
        token_layer: str = "stages[2]",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.token_layer = token_layer
        self.body = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.proj = nn.Linear(self.body.num_features, emb_dim)
        self._capture_tokens: bool = False
        self._captured_tokens: torch.Tensor | None = None

        target_mod = self.body.stages[2] if token_layer == "stages[2]" else self.body.layer3
        target_mod.register_forward_hook(self._hook_tokens)

    def _hook_tokens(self, _mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        if not self._capture_tokens:
            return
        b, c, h, w = out.shape
        self._captured_tokens = out.permute(0, 2, 3, 1).reshape(b, h * w, c)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.body(x)), p=2, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x)

    def forward_with_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._capture_tokens = True
        self._captured_tokens = None
        try:
            emb = self.embed(x)
        finally:
            self._capture_tokens = False
        if self._captured_tokens is None:
            raise RuntimeError("Forward hook không bắt được token")
        tokens = self._captured_tokens
        self._captured_tokens = None
        return emb, tokens


def bw_batch_to_tensor(
    batch_bw: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
) -> torch.Tensor:
    arr = (255.0 - batch_bw.astype(np.float32)) / 255.0
    x = torch.from_numpy(arr).to(device=device, dtype=torch.float32).unsqueeze(1).repeat(1, 3, 1, 1)
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


@dataclass
class LoadedWeights:
    name: str
    model_name: str
    path: Path
    sha256: str
    net: WriterNet
    device: torch.device
    manifest: dict[str, Any]
    trained_mssvs: frozenset[str]


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(
    pth_path: Path | str,
    device: torch.device,
    expected_model: str | None = None,
) -> LoadedWeights:
    path = Path(pth_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file trọng số: {path}")
    m_path = path.with_suffix(".json")
    if not m_path.is_file():
        raise FileNotFoundError(f"Thiếu file manifest đi kèm trọng số: {m_path}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    model_name = manifest["mo_hinh"]
    if expected_model is not None and model_name != expected_model:
        raise ValueError(f"Trọng số {path.name} là của {model_name}, không phải {expected_model}")

    spec = MODEL_REGISTRY[model_name]
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = WriterNet(
        backbone=ckpt.get("backbone", spec.backbone),
        emb_dim=int(manifest.get("emb_dim", 512)),
        pretrained=False,
        token_layer=manifest.get("tang_token", spec.token_layer),
    )
    net.body.load_state_dict(ckpt["body"])
    net.proj.load_state_dict(ckpt["proj"])
    net.to(device).eval()

    lop_info = (manifest.get("du_lieu") or {}).get("lop")
    trained_mssvs = frozenset(
        str(m) for m in (lop_info.get("mssv_da_hoc", []) if isinstance(lop_info, dict) else [])
    )
    return LoadedWeights(
        name=manifest.get("ten", path.stem),
        model_name=model_name,
        path=path,
        sha256=compute_file_sha256(path),
        net=net,
        device=device,
        manifest=manifest,
        trained_mssvs=trained_mssvs,
    )


def assert_no_leak(weights: LoadedWeights, claimed_mssv: str) -> None:
    if claimed_mssv in weights.trained_mssvs:
        raise AssertionError(
            f"Phát hiện rò rỉ: sinh viên {claimed_mssv} đã nằm trong tập dạy của trọng số {weights.name}"
        )


def read_half_split(csv_path: Path | str) -> dict[str, str]:
    out: dict[str, str] = {}
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[row["mssv"].strip()] = row["nua"].strip()
    return out


def make_fold4_split(mssvs) -> dict[str, int]:
    ordered = sorted({str(m).strip() for m in mssvs}, key=lambda s: hashlib.md5(s.encode("ascii")).hexdigest())
    n = len(ordered)
    base, rem = n // 4, n % 4
    out: dict[str, int] = {}
    pos = 0
    for g in range(4):
        sz = base + (1 if g < rem else 0)
        for m in ordered[pos : pos + sz]:
            out[m] = g
        pos += sz
    return out


class ModelRouter:
    def __init__(
        self,
        model_name: str,
        weights_list: list[LoadedWeights],
        half_split: dict[str, str] | None = None,
        fold4_split: dict[str, int] | None = None,
    ) -> None:
        self.model_name = model_name
        self.spec = MODEL_REGISTRY[model_name]
        self.half_split = half_split
        self.fold4_split = fold4_split
        self.weights_by_key: dict[str, LoadedWeights] = {}

        if self.spec.split == "none":
            if len(weights_list) != 1:
                raise ValueError(f"{model_name} cần đúng 1 file trọng số")
            self.weights_by_key["single"] = weights_list[0]
        elif self.spec.split == "half":
            if len(weights_list) != 2:
                raise ValueError(f"{model_name} cần đúng 2 file trọng số (hoc_dev, hoc_test)")
            for w in weights_list:
                lop = (w.manifest.get("du_lieu") or {}).get("lop") or {}
                learned = lop.get("nua_da_hoc")
                if learned in ("dev", "test"):
                    self.weights_by_key[f"hoc_{learned}"] = w
                elif "dev" in w.name:
                    self.weights_by_key["hoc_dev"] = w
                elif "test" in w.name:
                    self.weights_by_key["hoc_test"] = w
            if set(self.weights_by_key) != {"hoc_dev", "hoc_test"}:
                raise ValueError(f"Không xác định được cặp trọng số hoc_dev / hoc_test cho {model_name}")
        elif self.spec.split == "fold4":
            if len(weights_list) != 4:
                raise ValueError(f"{model_name} cần đúng 4 file trọng số (tru_0..tru_3)")
            for w in weights_list:
                lop = (w.manifest.get("du_lieu") or {}).get("lop") or {}
                grp = lop.get("nhom_cham")
                if grp is not None:
                    self.weights_by_key[f"tru_{grp}"] = w
                else:
                    for g in range(4):
                        if w.name.endswith(f"_{g}"):
                            self.weights_by_key[f"tru_{g}"] = w
            if set(self.weights_by_key) != {"tru_0", "tru_1", "tru_2", "tru_3"}:
                raise ValueError("Không xác định đủ 4 trọng số tru_0..tru_3 cho M2")

    @property
    def all_weights(self) -> dict[str, LoadedWeights]:
        return self.weights_by_key

    def select_key(self, claimed_mssv: str) -> str:
        if self.spec.split == "none":
            key = "single"
        elif self.spec.split == "half":
            if self.half_split and claimed_mssv in self.half_split:
                key = "hoc_test" if self.half_split[claimed_mssv] == "dev" else "hoc_dev"
            elif claimed_mssv in self.weights_by_key["hoc_dev"].trained_mssvs:
                key = "hoc_test"
            else:
                key = "hoc_dev"
        elif self.spec.split == "fold4":
            if self.fold4_split and claimed_mssv in self.fold4_split:
                key = f"tru_{self.fold4_split[claimed_mssv]}"
            else:
                key = "tru_0"
                for g in range(4):
                    cand = f"tru_{g}"
                    if claimed_mssv not in self.weights_by_key[cand].trained_mssvs:
                        key = cand
                        break
        else:
            raise ValueError(f"Kiểu chia không hợp lệ: {self.spec.split}")

        assert_no_leak(self.weights_by_key[key], claimed_mssv)
        return key

    def select_weight(self, claimed_mssv: str) -> LoadedWeights:
        return self.weights_by_key[self.select_key(claimed_mssv)]


# ==================== 2. CỬA SỐ 224x224, TRÍCH ĐẶC TRƯNG & VLAD ====================

def extract_windows(bw: np.ndarray, cfg: FeaturesConfig) -> list[np.ndarray]:
    win_sz, stride = cfg.win_size, cfg.win_stride
    h, w = bw.shape[:2]
    pad_h, pad_w = max(0, win_sz - h), max(0, win_sz - w)
    padded = np.pad(bw, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0) if (pad_h or pad_w) else bw

    ph, pw = padded.shape[:2]
    ys = list(range(0, ph - win_sz + 1, stride))
    if ys[-1] != ph - win_sz:
        ys.append(ph - win_sz)
    xs = list(range(0, pw - win_sz + 1, stride))
    if xs[-1] != pw - win_sz:
        xs.append(pw - win_sz)

    area = float(win_sz * win_sz)
    candidates = [
        (float(np.count_nonzero(padded[y : y + win_sz, x : x + win_sz])) / area, y, x, padded[y : y + win_sz, x : x + win_sz])
        for y in ys
        for x in xs
    ]
    kept = [c[3] for c in candidates if c[0] >= cfg.win_min_ink]
    if len(kept) < cfg.win_min_keep:
        ranked = sorted(candidates, key=lambda c: (c[0], c[1], c[2]), reverse=True)
        return [c[3] for c in ranked[: cfg.win_min_keep]]
    return kept


def ink_cell_mask(win_bw: np.ndarray, cfg: FeaturesConfig) -> np.ndarray:
    grid = cfg.token_grid
    frac = cv2.resize((win_bw > 0).astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA).ravel()
    idx = np.flatnonzero(frac * 256.0 >= cfg.cell_min_ink_256 - 1e-5)
    if idx.size == 0 and np.any(win_bw > 0):
        idx = np.argsort(-frac, kind="stable")[: cfg.cell_fallback_keep]
    return idx


class FeatureCache:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, weight_sha: str, device_type: str, ref: ExamRef) -> Path:
        h = hashlib.sha256()
        for p in ref.files:
            h.update(p.name.encode("utf-8"))
            if p.is_file():
                with p.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
        return self.root / f"{weight_sha[:16]}_{device_type}_{h.hexdigest()[:24]}_s{ref.seed}.npz"

    def load(self, weight_sha: str, device_type: str, ref: ExamRef) -> tuple[np.ndarray, np.ndarray] | None:
        p = self._entry_path(weight_sha, device_type, ref)
        if not p.is_file():
            return None
        try:
            with np.load(p) as d:
                return d["tokens"].astype(np.float32), d["emb"].astype(np.float32)
        except Exception:
            return None

    def save(self, weight_sha: str, device_type: str, ref: ExamRef, tokens: np.ndarray, emb: np.ndarray) -> None:
        np.savez_compressed(self._entry_path(weight_sha, device_type, ref), tokens=tokens, emb=emb)


@dataclass
class ExamFeatures:
    tokens: list[np.ndarray]
    emb: np.ndarray


def sample_exam_tokens(
    windows: list[np.ndarray],
    win_tokens: np.ndarray,
    seed: int,
    cfg: Config,
) -> np.ndarray:
    fcfg = cfg.features
    rng = np.random.default_rng(seed)
    sampled_per_win: list[np.ndarray] = []
    c_dim = win_tokens.shape[-1]

    for w_idx, win_bw in enumerate(windows):
        keep_idx = ink_cell_mask(win_bw, fcfg)
        if keep_idx.size == 0:
            continue
        tok = win_tokens[w_idx, keep_idx].astype(np.float32)
        tok = tok / (np.linalg.norm(tok, axis=1, keepdims=True) + 1e-6)
        k = min(len(tok), fcfg.tokens_per_window)
        sampled_per_win.append(tok[rng.choice(len(tok), size=k, replace=False)])

    if not sampled_per_win:
        return np.zeros((0, c_dim), dtype=np.float32)

    all_tok = np.concatenate(sampled_per_win, axis=0)
    m = min(len(all_tok), fcfg.max_tokens_per_exam)
    return all_tok[rng.choice(len(all_tok), size=m, replace=False)].astype(np.float32)


def extract_features(
    exams: list[Exam],
    weights: LoadedWeights,
    cfg: Config,
    cache: FeatureCache | None = None,
) -> ExamFeatures:
    fcfg = cfg.features
    tokens_out: list[np.ndarray] = []
    embs_out = np.zeros((len(exams), fcfg.emb_dim), dtype=np.float32)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if weights.device.type == "cuda"
        else nullcontext()
    )

    for idx, exam in enumerate(exams):
        cached = cache.load(weights.sha256, weights.device.type, exam.ref) if cache is not None else None
        if cached is not None:
            tok, mean_emb = cached
        else:
            windows: list[np.ndarray] = []
            for page_bw in exam.pages:
                windows.extend(extract_windows(page_bw, fcfg))
            if not windows:
                windows = [np.zeros((fcfg.win_size, fcfg.win_size), dtype=np.uint8)]
            win_arr = np.stack(windows, axis=0)
            embs_l, toks_l = [], []
            with torch.no_grad():
                for start in range(0, len(win_arr), fcfg.infer_batch_size):
                    x = bw_batch_to_tensor(
                        win_arr[start : start + fcfg.infer_batch_size],
                        fcfg.imagenet_mean,
                        fcfg.imagenet_std,
                        weights.device,
                    )
                    with amp_ctx:
                        eb, tb = weights.net.forward_with_tokens(x)
                    embs_l.append(eb.float().cpu().numpy())
                    toks_l.append(tb.float().cpu().numpy())

            mean_emb = np.concatenate(embs_l, axis=0).mean(axis=0).astype(np.float32)
            enorm = float(np.linalg.norm(mean_emb))
            if enorm > 0:
                mean_emb = mean_emb / enorm
            tok = sample_exam_tokens(windows, np.concatenate(toks_l, axis=0), exam.ref.seed, cfg)
            if cache is not None:
                cache.save(weights.sha256, weights.device.type, exam.ref, tok, mean_emb)

        tokens_out.append(tok)
        embs_out[idx] = mean_emb

    return ExamFeatures(tokens=tokens_out, emb=embs_out)


def fit_vlad_centers(tokens_by_exam: list[np.ndarray], pool_indices: np.ndarray, cfg: FeaturesConfig) -> np.ndarray:
    pool_chunks = [tokens_by_exam[int(i)] for i in pool_indices if len(tokens_by_exam[int(i)]) > 0]
    if not pool_chunks:
        raise ValueError("Tập mốc không có token nào để học cụm VLAD")
    all_pool = np.concatenate(pool_chunks, axis=0)
    rng = np.random.default_rng(0)
    sel = rng.choice(len(all_pool), size=min(len(all_pool), cfg.vlad_max_fit_tokens), replace=False)
    km = MiniBatchKMeans(
        n_clusters=cfg.vlad_clusters,
        n_init=cfg.kmeans_n_init,
        random_state=cfg.kmeans_seed,
        batch_size=cfg.kmeans_batch_size,
    )
    km.fit(all_pool[sel])
    return km.cluster_centers_.astype(np.float32)


def encode_vlad(tokens: np.ndarray, centers: np.ndarray) -> np.ndarray:
    k, c_dim = centers.shape
    if len(tokens) == 0:
        return np.zeros(k * c_dim, dtype=np.float32)
    dists = np.sum(tokens * tokens, axis=1, keepdims=True) + np.sum(centers * centers, axis=1) - 2.0 * (tokens @ centers.T)
    assign = np.argmin(dists, axis=1)
    v = np.zeros((k, c_dim), dtype=np.float32)
    for c in range(k):
        mask = assign == c
        if np.any(mask):
            s = (tokens[mask] - centers[c]).sum(axis=0)
            v[c] = s / (float(np.linalg.norm(s)) + 1e-12)
    flat = v.ravel()
    flat = np.sign(flat) * np.sqrt(np.abs(flat))
    norm = float(np.linalg.norm(flat))
    return (flat / norm if norm > 0 else flat).astype(np.float32)


def encode_vlad_all(tokens_by_exam: list[np.ndarray], centers: np.ndarray) -> np.ndarray:
    k, c_dim = centers.shape
    out = np.zeros((len(tokens_by_exam), k * c_dim), dtype=np.float32)
    for idx, tok in enumerate(tokens_by_exam):
        out[idx] = encode_vlad(tok, centers)
    return out


# ==================== 3. EXEMPLAR-SVM, CHẤM BỘ LOO, Z-SCORE & KẾT LUẬN ====================

def select_pool_indices(
    exams: list[Exam],
    pool_mode: str = "all",
    split_mssvs: set[str] | None = None,
) -> np.ndarray:
    if pool_mode == "all":
        idx = [i for i, ex in enumerate(exams) if ex.usable]
    elif pool_mode == "split":
        if not split_mssvs:
            raise ValueError("Chế độ --pool split yêu cầu file chia_nua.csv (--split)")
        idx = [i for i, ex in enumerate(exams) if ex.usable and ex.ref.mssv in split_mssvs]
    else:
        raise ValueError(f"Chế độ pool không hợp lệ: {pool_mode}")
    return np.array(idx, dtype=np.int64)


def build_cohort(
    exams: list[Exam],
    pool_indices: np.ndarray,
    exam_idx: int,
    claimed_mssv: str,
    exclude_indices: frozenset[int] | None = None,
) -> list[int]:
    sess_i = exams[exam_idx].ref.session
    return [
        int(raw_k)
        for raw_k in pool_indices
        if int(raw_k) != exam_idx
        and exams[int(raw_k)].ref.mssv != claimed_mssv
        and exams[int(raw_k)].ref.session != sess_i
        and (exclude_indices is None or int(raw_k) not in exclude_indices)
    ]


class FeatureESVM:
    def __init__(self, features: np.ndarray, exams: list[Exam], pool_indices: np.ndarray, cfg: Config) -> None:
        self.exams = exams
        self.pool_indices = pool_indices
        self.cfg = cfg

        x_pool = features[pool_indices]
        mean = x_pool.mean(axis=0, dtype=np.float64)
        std = x_pool.std(axis=0, ddof=0, dtype=np.float64)
        z = (features.astype(np.float64) - mean) / (std + 1e-6)
        xn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        self.gram = xn @ xn.T
        self._scores_cache: dict[tuple[int, str, frozenset[int] | None], np.ndarray] = {}
        self.scale = self._compute_scale()

    def _get_row_scores(
        self, exam_i: int, claimed_mssv: str, exclude_indices: frozenset[int] | None = None
    ) -> np.ndarray:
        key = (exam_i, claimed_mssv, exclude_indices)
        if key in self._scores_cache:
            return self._scores_cache[key]
        cohort = build_cohort(self.exams, self.pool_indices, exam_i, claimed_mssv, exclude_indices)
        if not cohort:
            raise ValueError(f"Cohort rỗng cho bài {exam_i} của SV {claimed_mssv}")
        tr = np.array([exam_i, *cohort], dtype=np.int64)
        y = np.zeros(len(tr), dtype=np.int32)
        y[0] = 1
        clf = SVC(kernel="precomputed", C=self.cfg.scoring.esvm_c, class_weight="balanced")
        clf.fit(self.gram[np.ix_(tr, tr)], y)
        scores = clf.decision_function(self.gram[:, tr]).astype(np.float64)
        self._scores_cache[key] = scores
        return scores

    def pair_score(
        self, i: int, j: int, claimed_mssv: str, exclude_indices: frozenset[int] | None = None
    ) -> float:
        f_ij = float(self._get_row_scores(i, claimed_mssv, exclude_indices)[j])
        f_ji = float(self._get_row_scores(j, claimed_mssv, exclude_indices)[i])
        return 0.5 * (f_ij + f_ji)

    def _compute_scale(self) -> float:
        sub = [int(x) for x in self.pool_indices[: min(len(self.pool_indices), self.cfg.scoring.scale_pool_limit)]]
        vals = [
            self.pair_score(sub[u], sub[v], self.exams[sub[u]].ref.mssv)
            for u in range(len(sub))
            for v in range(u + 1, len(sub))
        ]
        return (float(np.std(np.array(vals, dtype=np.float64), ddof=0)) + 1e-9) if vals else 1.0


class PairScorer:
    def __init__(
        self,
        exams: list[Exam],
        esvm_by_weight: dict[str, tuple[FeatureESVM, FeatureESVM]],
        router: ModelRouter,
    ) -> None:
        self.exams = exams
        self.esvm_by_weight = esvm_by_weight
        self.router = router

    def score(
        self,
        i: int,
        j: int,
        claimed_mssv: str,
        feature_mode: str = "vlad_emb",
        exclude_indices: frozenset[int] | None = None,
    ) -> float:
        vlad_esvm, emb_esvm = self.esvm_by_weight[self.router.select_key(claimed_mssv)]
        if feature_mode == "vlad_emb":
            return float(
                vlad_esvm.pair_score(i, j, claimed_mssv, exclude_indices) / vlad_esvm.scale
                + emb_esvm.pair_score(i, j, claimed_mssv, exclude_indices) / emb_esvm.scale
            )
        if feature_mode == "vlad":
            return float(vlad_esvm.pair_score(i, j, claimed_mssv, exclude_indices) / vlad_esvm.scale)
        if feature_mode == "emb":
            return float(emb_esvm.pair_score(i, j, claimed_mssv, exclude_indices) / emb_esvm.scale)
        raise ValueError(f"feature_mode không hợp lệ: {feature_mode}")


def build_scorer(
    exams: list[Exam],
    feats_by_weight_key: dict[str, ExamFeatures],
    pool_indices: np.ndarray,
    router: ModelRouter,
    cfg: Config,
) -> PairScorer:
    esvm_by_weight: dict[str, tuple[FeatureESVM, FeatureESVM]] = {}
    for w_key, feats in feats_by_weight_key.items():
        centers = fit_vlad_centers(feats.tokens, pool_indices, cfg.features)
        vlad_mat = encode_vlad_all(feats.tokens, centers)
        esvm_by_weight[w_key] = (
            FeatureESVM(vlad_mat, exams, pool_indices, cfg),
            FeatureESVM(feats.emb, exams, pool_indices, cfg),
        )
    return PairScorer(exams=exams, esvm_by_weight=esvm_by_weight, router=router)


@dataclass(frozen=True)
class SetResult:
    score: float
    deviant_session: str
    deviant_exam_idx: int
    lowest_pair: tuple[str, str]
    lowest_pair_score: float
    pairs: list[tuple[str, str, float]]


def score_set(
    scorer: PairScorer,
    idx: list[int],
    claimed_mssv: str,
    feature_mode: str = "vlad_emb",
    anti_leak: bool = False,
) -> SetResult:
    m = len(idx)
    if m < 2:
        raise ValueError("Cần ít nhất 2 bài đủ chữ để chấm bộ bài")
    exclude = frozenset(idx) if anti_leak else None
    s_mat = np.zeros((m, m), dtype=np.float64)
    pairs: list[tuple[str, str, float]] = []
    lowest_score = float("inf")
    lowest_pair = ("", "")

    for a in range(m):
        sa = scorer.exams[idx[a]].ref.session
        for b in range(a + 1, m):
            sb = scorer.exams[idx[b]].ref.session
            val = scorer.score(idx[a], idx[b], claimed_mssv, feature_mode=feature_mode, exclude_indices=exclude)
            s_mat[a, b] = s_mat[b, a] = val
            pairs.append((sa, sb, val))
            if val < lowest_score:
                lowest_score, lowest_pair = val, (sa, sb)

    loo = np.array([float(np.mean([s_mat[a, b] for b in range(m) if b != a])) for a in range(m)], dtype=np.float64)
    dev_pos = int(np.argmin(loo))
    dev_exam_idx = idx[dev_pos]
    return SetResult(
        score=float(loo[dev_pos]),
        deviant_session=scorer.exams[dev_exam_idx].ref.session,
        deviant_exam_idx=dev_exam_idx,
        lowest_pair=lowest_pair,
        lowest_pair_score=lowest_score,
        pairs=pairs,
    )


@dataclass(frozen=True)
class ClassDecision:
    enough_students: bool
    median: float | None
    mad: float | None
    tau: float | None
    z_by_sv: dict[str, float]
    rank_by_sv: dict[str, int]
    flagged: frozenset[str]


def compute_class_decision(results_by_sv: dict[str, SetResult], cfg: ScoringConfig) -> ClassDecision:
    ordered_svs = sorted(results_by_sv, key=lambda sv: (results_by_sv[sv].score, sv))
    rank_by_sv = {sv: i + 1 for i, sv in enumerate(ordered_svs)}
    if len(results_by_sv) < cfg.min_testable_students:
        return ClassDecision(False, None, None, None, {}, rank_by_sv, frozenset())

    vals = np.array([results_by_sv[sv].score for sv in ordered_svs], dtype=np.float64)
    med = float(np.median(vals))
    mad = float(cfg.mad_scale * np.median(np.abs(vals - med)))
    denom = mad if mad > 1e-12 else 1e-12
    tau = float(med + cfg.z_threshold * denom)
    z_by_sv = {sv: float((res.score - med) / denom) for sv, res in results_by_sv.items()}
    flagged = frozenset(sv for sv, res in results_by_sv.items() if res.score < tau)
    return ClassDecision(True, med, mad, tau, z_by_sv, rank_by_sv, flagged)


@dataclass
class Verdict:
    student: str
    mssv: str
    num_exams: int
    num_usable_exams: int
    ket_luan: str
    muc: str
    so_mo_hinh_bao: int
    z_by_model: dict[str, float | None]
    rank_by_model: dict[str, int | None]
    set_results: dict[str, SetResult]
    weights_used: dict[str, str]
    notes: list[str]
    z_hoten: float | None = None
    rank_hoten: int | None = None
    header_result: HeaderSetResult | None = None


def combine_verdicts(
    students: list[tuple[str, str, int, int, list[str]]],
    statuses: dict[str, str],
    decisions_by_model: dict[str, ClassDecision],
    results_by_model: dict[str, dict[str, SetResult]],
    weights_used_by_model: dict[str, dict[str, str]],
    header_class_res: HeaderClassResult | None = None,
) -> list[Verdict]:
    decision_models = [m for m in ("M1", "M2") if m in decisions_by_model]
    has_header_branch = header_class_res is not None
    if not decision_models and not has_header_branch:
        raise ValueError("Cần ít nhất một nhánh mô hình quyết định (M1, M2 hoặc H1)")

    enough_essay = bool(decision_models) and all(decisions_by_model[m].enough_students for m in decision_models)
    enough_header = bool(header_class_res and header_class_res.decision.enough_students)
    verdicts: list[Verdict] = []

    for student, mssv, n_exams, n_usable, base_notes in students:
        notes = list(base_notes)
        st = statuses[mssv]
        z_map = {m: dec.z_by_sv.get(mssv) for m, dec in decisions_by_model.items()}
        rank_map = {m: dec.rank_by_sv.get(mssv) for m, dec in decisions_by_model.items()}
        sv_results = {m: r[mssv] for m, r in results_by_model.items() if mssv in r}
        sv_weights = {m: w[mssv] for m, w in weights_used_by_model.items() if mssv in w}

        z_ht = header_class_res.decision.z_by_sv.get(mssv) if header_class_res else None
        rank_ht = header_class_res.decision.rank_by_sv.get(mssv) if header_class_res else None
        hdr_res = header_class_res.results_by_sv.get(mssv) if header_class_res else None
        hdr_flagged = bool(header_class_res and mssv in header_class_res.decision.flagged)
        if header_class_res:
            for hnt in header_class_res.notes_by_sv.get(mssv, []):
                if hnt not in notes:
                    notes.append(hnt)

        if st == STATUS_ONLY_ONE:
            verdicts.append(
                Verdict(student, mssv, n_exams, n_usable, STATUS_ONLY_ONE, "", 0, z_map, rank_map, sv_results, sv_weights, notes, z_ht, rank_ht, hdr_res)
            )
            continue

        if st == STATUS_LOW_TEXT:
            if enough_header and z_ht is not None:
                notes.append("chấm qua họ tên/chữ ký do tự luận dưới ngưỡng 80 nét")
                verdicts.append(
                    Verdict(
                        student, mssv, n_exams, n_usable,
                        VERDICT_FLAGGED if hdr_flagged else VERDICT_CLEAN,
                        LEVEL_REVIEW if hdr_flagged else "",
                        1 if hdr_flagged else 0,
                        z_map, rank_map, sv_results, sv_weights, notes, z_ht, rank_ht, hdr_res,
                    )
                )
            else:
                verdicts.append(
                    Verdict(student, mssv, n_exams, n_usable, STATUS_LOW_TEXT, "", 0, z_map, rank_map, sv_results, sv_weights, notes, z_ht, rank_ht, hdr_res)
                )
            continue

        if not enough_essay and not enough_header:
            notes.append("lớp quá ít người để đặt ngưỡng")
            verdicts.append(
                Verdict(student, mssv, n_exams, n_usable, VERDICT_TOO_SMALL, "", 0, z_map, rank_map, sv_results, sv_weights, notes, z_ht, rank_ht, hdr_res)
            )
            continue

        if len(decision_models) == 1:
            only_m = decision_models[0]
            notes.append(f"thiếu mô hình {'M2' if only_m == 'M1' else 'M1'}, kết luận chỉ dựa trên {only_m}")

        essay_flagged_count = sum(1 for m in decision_models if mssv in decisions_by_model[m].flagged)
        total_signals = essay_flagged_count + (1 if (enough_header and hdr_flagged) else 0)

        if len(decision_models) == 2 and enough_essay:
            if essay_flagged_count == 2 or (essay_flagged_count >= 1 and enough_header and hdr_flagged):
                ket_luan, muc = VERDICT_FLAGGED, LEVEL_CLEAR
            elif essay_flagged_count == 1 or (enough_header and hdr_flagged):
                ket_luan, muc = VERDICT_FLAGGED, LEVEL_REVIEW
            else:
                ket_luan, muc = VERDICT_CLEAN, ""
        elif len(decision_models) == 1 and enough_essay:
            if essay_flagged_count == 1 and enough_header and hdr_flagged:
                ket_luan, muc = VERDICT_FLAGGED, LEVEL_CLEAR
            elif essay_flagged_count == 1 or (enough_header and hdr_flagged):
                ket_luan, muc = VERDICT_FLAGGED, LEVEL_REVIEW
            else:
                ket_luan, muc = VERDICT_CLEAN, ""
        else:
            ket_luan = VERDICT_FLAGGED if hdr_flagged else VERDICT_CLEAN
            muc = LEVEL_REVIEW if hdr_flagged else ""

        if enough_header and hdr_flagged and essay_flagged_count == 0:
            notes.append("nghi vấn ở vùng họ tên/chữ ký đầu trang")
        if "M1" in sv_results and "M2" in sv_results and sv_results["M1"].deviant_session != sv_results["M2"].deviant_session:
            notes.append("hai mô hình không thống nhất bài lệch")
        if ket_luan == VERDICT_FLAGGED:
            dev_sessions = {sv_results[m].deviant_session for m in decision_models if m in sv_results}
            if hdr_flagged and hdr_res is not None:
                dev_sessions.add(hdr_res.deviant_session)
            if "buoi8" in dev_sessions:
                notes.append("bài lệch là buoi8 (lưu ý khác biệt máy quét đợt buổi 8)")

        verdicts.append(
            Verdict(
                student, mssv, n_exams, n_usable, ket_luan, muc,
                total_signals if has_header_branch else essay_flagged_count,
                z_map, rank_map, sv_results, sv_weights, notes, z_ht, rank_ht, hdr_res,
            )
        )
    return verdicts


def score_real_class(
    prep_exams: list[Exam],
    scorers_by_model: dict[str, PairScorer],
    cfg: Config,
) -> tuple[
    list[tuple[str, str, int, int, list[str]]],
    dict[str, str],
    dict[str, dict[str, SetResult]],
    dict[str, ClassDecision],
    dict[str, dict[str, str]],
]:
    statuses = compute_student_statuses(prep_exams)
    by_sv: dict[str, list[tuple[int, Exam]]] = {}
    for idx, ex in enumerate(prep_exams):
        by_sv.setdefault(ex.ref.mssv, []).append((idx, ex))

    students_info: list[tuple[str, str, int, int, list[str]]] = []
    usable_idx_by_sv: dict[str, list[int]] = {}
    for mssv in sorted(by_sv):
        items = by_sv[mssv]
        u_idx = [i for i, ex in items if ex.usable]
        usable_idx_by_sv[mssv] = u_idx
        notes: list[str] = []
        for _, ex in items:
            for nt in ex.notes:
                if nt not in notes:
                    notes.append(nt)
        students_info.append((items[0][1].ref.student, mssv, len(items), len(u_idx), notes))

    results_by_model: dict[str, dict[str, SetResult]] = {}
    decisions_by_model: dict[str, ClassDecision] = {}
    weights_used_by_model: dict[str, dict[str, str]] = {}
    for m_name, scorer in scorers_by_model.items():
        m_res = {
            mssv: score_set(scorer, usable_idx_by_sv[mssv], mssv)
            for mssv, st in statuses.items()
            if st == STATUS_TESTABLE
        }
        m_weights = {
            mssv: scorer.router.select_weight(mssv).name
            for mssv, st in statuses.items()
            if st == STATUS_TESTABLE
        }
        results_by_model[m_name] = m_res
        decisions_by_model[m_name] = compute_class_decision(m_res, cfg.scoring)
        weights_used_by_model[m_name] = m_weights

    return students_info, statuses, results_by_model, decisions_by_model, weights_used_by_model


@dataclass
class PreparedPipeline:
    exams: list[Exam]
    pool_indices: np.ndarray
    scorers_by_model: dict[str, PairScorer]
    loaded_weights_by_model: dict[str, list[LoadedWeights]]
    half_split: dict[str, str] | None
    fold4_split: dict[str, int] | None
    device: torch.device


def prepare_essay_pipeline(
    class_dir: Path | str,
    model_weight_paths: dict[str, list[Path]],
    pool_mode: str,
    cfg: Config,
    split_path: Path | str | None = None,
    cache_dir: Path | str | None = ".cache/features",
    device: torch.device | None = None,
) -> PreparedPipeline:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    refs = scan_class(class_dir)
    exam_cache = Path(cache_dir).parent / "exams" if cache_dir is not None else None
    exams = load_exams(refs, cfg, exam_cache_dir=exam_cache)

    half_split = read_half_split(split_path) if split_path is not None else None
    fold4_split = make_fold4_split(half_split.keys()) if half_split is not None else None
    split_mssvs = set(half_split.keys()) if half_split is not None else None

    pool_indices = select_pool_indices(exams, pool_mode=pool_mode, split_mssvs=split_mssvs)
    feat_cache = FeatureCache(cache_dir) if cache_dir is not None else None

    scorers_by_model: dict[str, PairScorer] = {}
    loaded_by_model: dict[str, list[LoadedWeights]] = {}
    for model_name, paths in model_weight_paths.items():
        if not paths:
            continue
        weights_list = [load_checkpoint(p, device=device, expected_model=model_name) for p in paths]
        loaded_by_model[model_name] = weights_list
        router = ModelRouter(model_name, weights_list, half_split=half_split, fold4_split=fold4_split)
        feats_by_key = {
            w_key: extract_features(exams, w_obj, cfg, cache=feat_cache)
            for w_key, w_obj in router.all_weights.items()
        }
        scorers_by_model[model_name] = build_scorer(exams, feats_by_key, pool_indices, router, cfg)

    return PreparedPipeline(exams, pool_indices, scorers_by_model, loaded_by_model, half_split, fold4_split, device)
