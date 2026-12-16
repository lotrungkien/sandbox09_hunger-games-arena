"""So sanh cac dieu kien phase 2 (khong can pandas).

  python analyze2.py runs              -> runs/phase2_random, phase2_drama, phase2_stop
  python analyze2.py runs phase2b_     -> runs/phase2b_random, ...
"""
import csv
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
prefix = sys.argv[2] if len(sys.argv) > 2 else "phase2_"
COLS = ["escape", "towers_down", "workers", "betrayals", "alliances", "fit_mean", "gm_fit_mean", "gm_drops",
        "gm_drops_at_tower", "gm_hazards_at_tower", "gm_drops_at_cluster", "gm_drop_weapon", "gm_drop_toolkit",
        "gm_repairs", "gm_tower_hits", "rush_rate", "timeout", "duration"]
SHORT = ["thoat", "thapTat", "thoPha", "phanBoi", "lienMinh", "fit", "gmFit", "tha", "thaThap", "hiemThap",
         "thaDong", "vuKhi", "dongNghe", "sua", "danTho", "laoKho", "hetGio", "thoiGian"]


def load(p):
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


data = {}
for m in ["random", "drama", "stop"]:
    p = os.path.join(root, f"{prefix}{m}", "metrics.csv")
    if os.path.exists(p):
        data[m] = load(p)
if not data:
    sys.exit(f"Khong tim thay {root}/{prefix}*/metrics.csv")

print(f"=== {prefix.rstrip('_').upper()}: nguoi choi va quan tro cung tien hoa ===\n")
for m, d in data.items():
    g = d["gen"].astype(int)
    blk = max(10, len(g) // 12)
    print(f"--- Dieu kien: {m}  ({len(g)} the he, moi dong = trung binh {blk} the he) ---")
    cols = [c for c in COLS if c in d]
    print("khoi  " + " ".join(f"{SHORT[COLS.index(c)]:>8s}" for c in cols))
    for b0 in range(0, g.max() + 1, blk):
        sel = (g >= b0) & (g < b0 + blk)
        if sel.any():
            print(f"{b0:4d}  " + " ".join(f"{d[c][sel].mean():8.2f}" for c in cols))
    print()

print("=== Cuoc noi day song duoc bao lau? ===")
print("(the he dau tien ma ti le thoat trung binh 10 the he < 10%; '-' = khong bao gio sup)\n")
for m, d in data.items():
    e = d["escape"]
    roll = np.convolve(e, np.ones(10) / 10, mode="valid")    # roll[i] = TB the he i..i+9
    dead = np.where(roll < 0.10)[0]
    first = int(d["gen"][dead[0] + 9]) if len(dead) else None
    back = ""
    if first is not None:
        after = np.where((roll > 0.30) & (d["gen"][9:] > first + 10))[0]
        back = f", noi day lai tu the he {int(d['gen'][after[0] + 9])}" if len(after) else ", khong noi day lai"
    print(f"  {m:7s}: sup o the he {first if first is not None else '-'}{back}; "
          f"thoat TB 50 the he cuoi = {e[-50:].mean():.2f}")
