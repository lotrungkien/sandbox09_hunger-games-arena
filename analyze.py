"""Tom tat metrics.csv cua mot lan chay: in xu huong theo tung moc the he.

python analyze.py runs/phase1
"""
import csv
import os
import sys

import numpy as np

COLS = [("fit_best", "fit tot nhat"), ("duration", "do dai tran"), ("alliances", "lien minh/tran"),
        ("betrayals", "phan boi/tran"), ("bet_asleep", "phan boi luc ngu"), ("bet_tower", "phan boi tai thap"),
        ("towers_down", "thap tat/tran"), ("escape", "ty le thoat"), ("hits", "don danh/tran"),
        ("elim_first60", "loai 60s dau"), ("rush_rate", "ty le lao vao kho"), ("rush_fit", "diem nhom lao vao"),
        ("flee_fit", "diem nhom chay"), ("chan_time", "giay pha thap/tran"), ("accept_gene", "nguong tin nguoi")]


def main(run_dir, step=None):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"), encoding="utf-8")))
    if not rows:
        print("chua co du lieu")
        return
    n = len(rows)
    step = step or max(1, n // 10)
    print(f"{'the he':>7} " + " ".join(f"{lbl[:12]:>12}" for _, lbl in COLS))
    for s in range(0, n, step):
        chunk = rows[s:s + step]
        vals = [np.mean([float(r[c]) for r in chunk]) for c, _ in COLS]
        print(f"{chunk[0]['gen']:>7} " + " ".join(f"{v:12.3f}" for v in vals))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
