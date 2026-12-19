from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from thiho.preprocess.exam import Exam


@dataclass(frozen=True)
class TrialSet:
    y: int                       # 0 = thật, 1 = giả
    loai: str                    # "that" | "lop" | "ngoai"
    claimed: str                 # MSSV chủ bộ đang ghi tên
    idx: tuple[int, ...]         # chỉ số bài trong danh sách exams
    impostor_mssv: str | None = None


def make_full_trial_sets(
    exams: list[Exam],
    split_mssvs: set[str] | None = None,
) -> list[TrialSet]:
    usable_by_sv: dict[str, list[int]] = {}
    usable_by_sess: dict[str, list[int]] = {}

    for idx, ex in enumerate(exams):
        if not ex.usable:
            continue
        usable_by_sv.setdefault(ex.ref.mssv, []).append(idx)
        usable_by_sess.setdefault(ex.ref.session, []).append(idx)

    sets: list[TrialSet] = []
    for sv in sorted(usable_by_sv):
        mine = usable_by_sv[sv]
        if len(mine) < 2:
            continue

        sets.append(TrialSet(y=0, loai="that", claimed=sv, idx=tuple(mine), impostor_mssv=None))
        for e in mine:
            sess = exams[e].ref.session
            rest = [x for x in mine if x != e]
            for j in usable_by_sess.get(sess, []):
                imp_sv = exams[j].ref.mssv
                if imp_sv == sv:
                    continue
                if split_mssvs is not None:
                    loai = "lop" if imp_sv in split_mssvs else "ngoai"
                else:
                    loai = "lop"
                sets.append(
                    TrialSet(
                        y=1,
                        loai=loai,
                        claimed=sv,
                        idx=tuple([*rest, j]),
                        impostor_mssv=imp_sv,
                    )
                )
    return sets


def load_standard_trial_sets(
    exams: list[Exam],
    json_path: Path | str,
) -> tuple[list[TrialSet], dict[str, int]]:
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    items = raw["chuan"]

    raw_counts = {
        "total": len(items),
        "that": sum(1 for it in items if it["y"] == 0),
        "gia": sum(1 for it in items if it["y"] == 1),
        "lop": sum(1 for it in items if it["y"] == 1 and it["loai"] == "lop"),
        "ngoai": sum(1 for it in items if it["y"] == 1 and it["loai"] == "ngoai"),
    }

    usable_lookup: dict[tuple[str, str], int] = {
        (ex.ref.mssv, ex.ref.session): idx for idx, ex in enumerate(exams) if ex.usable
    }

    sets: list[TrialSet] = []
    for it in items:
        sv = str(it["sv"])
        y = int(it["y"])
        loai = str(it["loai"])
        docs = [(str(d[0]), str(d[1])) for d in it["docs"]]

        idx = [usable_lookup[d] for d in docs if d in usable_lookup]
        if len(idx) < 2:
            continue

        imp_sv: str | None = None
        if y == 1:
            others = [m for m, _ in docs if m != sv]
            imp_sv = others[0] if others else None

        sets.append(
            TrialSet(
                y=y,
                loai=loai,
                claimed=sv,
                idx=tuple(idx),
                impostor_mssv=imp_sv,
            )
        )
    return sets, raw_counts
