from __future__ import annotations

import cv2
import numpy as np

from thiho.config import Config


class WriterBatchSampler:
    """Bộ lấy mẫu crop + tăng cường giữ đúng thứ tự gọi ngẫu nhiên ở Mục 8.15."""

    def __init__(self, pages: list[tuple[str, np.ndarray]], cfg: Config) -> None:
        grouped: dict[str, list[np.ndarray]] = {}
        for label, bw in pages:
            grouped.setdefault(label, []).append(bw)

        self.writers = sorted(grouped.keys())
        self.pages_by_writer = [grouped[w] for w in self.writers]
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.training.seed)

        k_sz = cfg.training.aug_kernel
        self._morph_kernel = np.ones((k_sz, k_sz), dtype=np.uint8)

    @property
    def num_writers(self) -> int:
        return len(self.writers)

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        tcfg = self.cfg.training
        win_sz = self.cfg.features.win_size
        b_sz = tcfg.batch_size
        n_writers = len(self.writers)

        ys = self.rng.integers(0, n_writers, size=b_sz)
        crops = np.zeros((b_sz, win_sz, win_sz), dtype=np.uint8)

        for i, raw_y in enumerate(ys):
            y = int(raw_y)
            w_pages = self.pages_by_writer[y]
            page_idx = int(self.rng.integers(len(w_pages)))
            img = w_pages[page_idx]

            scale = float(self.rng.uniform(tcfg.crop_scale_min, tcfg.crop_scale_max))
            c = max(1, int(win_sz / scale))

            h, w = img.shape[:2]
            if h < c or w < c:
                img = np.pad(
                    img,
                    ((0, max(0, c - h)), (0, max(0, c - w))),
                    mode="constant",
                    constant_values=0,
                )
                h, w = img.shape[:2]

            best_crop: np.ndarray | None = None
            best_ink = -1.0
            area = float(c * c)
            for _ in range(tcfg.crop_max_tries):
                ry = int(self.rng.integers(0, h - c + 1))
                rx = int(self.rng.integers(0, w - c + 1))
                cand = img[ry : ry + c, rx : rx + c]
                ink = float(np.count_nonzero(cand)) / area
                if ink >= tcfg.crop_min_ink:
                    best_crop = cand
                    break
                if ink > best_ink:
                    best_ink = ink
                    best_crop = cand

            assert best_crop is not None
            resized = cv2.resize(best_crop, (win_sz, win_sz), interpolation=cv2.INTER_AREA)
            bw = ((resized > tcfg.crop_rebin_thresh) * 255).astype(np.uint8)

            u = float(self.rng.random())
            if u < tcfg.aug_dilate_prob:
                bw = cv2.dilate(bw, self._morph_kernel)
            elif u < tcfg.aug_dilate_prob + tcfg.aug_erode_prob:
                bw = cv2.erode(bw, self._morph_kernel)

            crops[i] = bw

        return crops, ys.astype(np.int64)
