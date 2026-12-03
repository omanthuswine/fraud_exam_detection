from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import yaml


@dataclass(frozen=True)
class RegionSpec:
    header: tuple[int, int, int, int]
    work: tuple[int, int, int, int] | None


@dataclass(frozen=True)
class PageConfig:
    render_dpi: int = 200
    template_dpi: int = 150
    fw_150: int = 1000
    fh_150: int = 1500
    pad_150: int = 40
    crop_w_150: int = 1040
    corner_thresh: int = 100
    corner_w_min_150: float = 19.0
    corner_w_max_150: float = 30.0
    corner_h_min_150: float = 13.0
    corner_h_max_150: float = 30.0
    corner_top_cut_h_150: float = 22.0
    corner_top_cut_offset_150: float = 11.5
    corner_solidity_min: float = 0.8
    corner_x_margin: float = 0.25
    corner_y_margin: float = 0.15
    geom_aspect_min: float = 1.35
    geom_aspect_max: float = 1.65
    geom_min_width_ratio: float = 0.6
    unaligned_tall_ratio: float = 1.2
    unaligned_full_width: int = 1700
    unaligned_top_drop: float = 0.22

    @property
    def scale(self) -> float:
        return self.render_dpi / self.template_dpi

    @property
    def fw(self) -> int:
        return int(self.fw_150 * self.scale)

    @property
    def fh(self) -> int:
        return int(self.fh_150 * self.scale)

    @property
    def pad(self) -> int:
        return int(self.pad_150 * self.scale)

    @property
    def aligned_width(self) -> int:
        return self.fw + 2 * self.pad

    @property
    def aligned_height(self) -> int:
        return self.fh + 2 * self.pad

    @property
    def crop_width(self) -> int:
        return round(self.crop_w_150 * self.scale)


@dataclass(frozen=True)
class SheetConfig:
    detect_width: int = 1080
    detect_height: int = 1580
    hough_dp: float = 1.0
    hough_min_dist: float = 12.0
    hough_param1: float = 100.0
    hough_param2: float = 14.0
    hough_min_radius: int = 6
    hough_max_radius: int = 10
    mcq_roi: tuple[int, int, int, int] = (40, 560, 1060, 1520)
    mcq_min_circles: int = 300
    mssv_roi: tuple[int, int, int, int] = (650, 200, 1075, 520)
    mssv_min_circles: int = 40
    mssv_row_gap: float = 7.0
    mssv_min_row_circles: int = 4
    mssv_step_min: float = 17.0
    mssv_step_max: float = 25.0
    mssv_min_rows: int = 10
    gop_r0_min: float = 275.0
    gop: RegionSpec = RegionSpec((150, 150, 640, 345), (20, 770, 1060, 1352))
    tuluan: RegionSpec = RegionSpec((185, 148, 640, 360), (20, 450, 1060, 1545))
    tracnghiem: RegionSpec = RegionSpec((185, 148, 640, 360), None)

    def region_for(self, sheet_type: str) -> RegionSpec:
        if sheet_type == "gop":
            return self.gop
        if sheet_type == "tuluan":
            return self.tuluan
        if sheet_type == "tracnghiem":
            return self.tracnghiem
        raise ValueError(f"Loại phiếu không hợp lệ: {sheet_type}")


@dataclass(frozen=True)
class BinarizeConfig:
    left_margin_exam: int = 190
    left_margin_cvl: int = 0
    blur_ksize: int = 3
    adaptive_block: int = 41
    adaptive_c: int = 18
    line_kernel_len: int = 90
    line_dilate_ksize: int = 3
    min_cc_area: int = 12
    min_stroke_area: int = 30
    min_usable_strokes: int = 80


@dataclass(frozen=True)
class FeaturesConfig:
    emb_dim: int = 512
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    win_size: int = 224
    win_stride: int = 112
    win_min_ink: float = 0.02
    win_min_keep: int = 4
    token_grid: int = 14
    cell_min_ink_256: float = 10.0
    cell_fallback_keep: int = 8
    tokens_per_window: int = 24
    max_tokens_per_exam: int = 2000
    infer_batch_size: int = 64
    vlad_clusters: int = 32
    vlad_max_fit_tokens: int = 60000
    kmeans_n_init: int = 3
    kmeans_seed: int = 0
    kmeans_batch_size: int = 4096


@dataclass(frozen=True)
class ScoringConfig:
    esvm_c: float = 1.0
    scale_pool_limit: int = 40
    z_threshold: float = -2.0
    mad_scale: float = 1.4826
    min_testable_students: int = 10


@dataclass(frozen=True)
class TrainingConfig:
    cvl_url: str = "https://zenodo.org/records/1492267/files/cvl-database-cropped-1-1.zip?download=1"
    cvl_retries: int = 3
    cvl_scale: float = 2.0 / 3.0
    cvl_min_ink: float = 0.005
    steps: int = 2500
    batch_size: int = 64
    cosface_s: float = 30.0
    cosface_m: float = 0.25
    lr_body: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 1e-4
    pct_start: float = 0.1
    seed: int = 0
    crop_scale_min: float = 0.8
    crop_scale_max: float = 1.25
    crop_max_tries: int = 10
    crop_min_ink: float = 0.02
    crop_rebin_thresh: int = 64
    aug_dilate_prob: float = 0.2
    aug_erode_prob: float = 0.2
    aug_kernel: int = 2
    ema_decay: float = 0.98
    log_steps: tuple[int, ...] = (0, 500, 1000, 1500, 2000, 2499)


@dataclass(frozen=True)
class Config:
    page: PageConfig = PageConfig()
    sheet: SheetConfig = SheetConfig()
    binarize: BinarizeConfig = BinarizeConfig()
    features: FeaturesConfig = FeaturesConfig()
    scoring: ScoringConfig = ScoringConfig()
    training: TrainingConfig = TrainingConfig()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_yaml_path() -> Path:
    # Tìm configs/default.yaml từ gốc repo hoặc thư mục làm việc
    candidates = [
        Path.cwd() / "configs" / "default.yaml",
        Path(__file__).resolve().parents[2] / "configs" / "default.yaml",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("Không tìm thấy configs/default.yaml")


def load_config(path: Path | str | None = None) -> Config:
    if path is None:
        try:
            yaml_path = _default_yaml_path()
        except FileNotFoundError:
            return Config()
    else:
        yaml_path = Path(path)

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    sheet_raw = dict(raw.get("sheet", {}))
    regions_raw = sheet_raw.pop("regions_150", {})
    for key in ("mcq_roi", "mssv_roi"):
        if key in sheet_raw:
            sheet_raw[key] = tuple(sheet_raw[key])
    for stype in ("gop", "tuluan", "tracnghiem"):
        if stype in regions_raw:
            r = regions_raw[stype]
            sheet_raw[stype] = RegionSpec(
                header=tuple(r["header"]),
                work=tuple(r["work"]) if r.get("work") is not None else None,
            )

    feat_raw = dict(raw.get("features", {}))
    for key in ("imagenet_mean", "imagenet_std"):
        if key in feat_raw:
            feat_raw[key] = tuple(feat_raw[key])

    train_raw = dict(raw.get("training", {}))
    if "log_steps" in train_raw:
        train_raw["log_steps"] = tuple(train_raw["log_steps"])

    return Config(
        page=PageConfig(**raw.get("page", {})),
        sheet=SheetConfig(**sheet_raw),
        binarize=BinarizeConfig(**raw.get("binarize", {})),
        features=FeaturesConfig(**feat_raw),
        scoring=ScoringConfig(**raw.get("scoring", {})),
        training=TrainingConfig(**train_raw),
    )
