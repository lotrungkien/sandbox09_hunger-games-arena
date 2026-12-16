"""So sanh cac the gioi chuyen pha (khong can pandas): python analyze_pha.py runs > runs\\tom_tat_chuyen_pha.txt"""
import csv
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
WORLDS = [(30, "phase2b2_"), (45, "pha45_"), (60, "pha60_")]


def load(p):
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def collapse(d):
    roll = np.convolve(d["escape"], np.ones(10) / 10, mode="valid")
    idx = np.where(roll < 0.10)[0]
    return int(d["gen"][idx[0] + 9]) if len(idx) else None


print("=== CHUYEN PHA: cung bo nao nguoi choi (the he 924), chi khac thoi gian thao tac thap ===\n")
hdr = ["the gioi", "quan tro", "the he", "sup o", "thoat 10 dau", "thoat 50 cuoi", "tho 50 cuoi", "phan boi 50 cuoi",
       "lien minh 50 cuoi", "hiem hoa vao dam dong", "thoi gian tran"]
print(" | ".join(hdr))
for chan, pre in WORLDS:
    for m in ["random", "stop", "drama"]:
        p = os.path.join(root, f"{pre}{m}", "metrics.csv")
        if not os.path.exists(p):
            continue
        d = load(p)
        c = collapse(d)
        t = slice(-50, None)
        print(" | ".join(str(x) for x in [
            f"{chan} s", m, len(d["gen"]), c if c is not None else "-", f"{d['escape'][:10].mean():.2f}",
            f"{d['escape'][t].mean():.2f}", f"{d['workers'][t].mean():.1f}", f"{d['betrayals'][t].mean():.1f}",
            f"{d['alliances'][t].mean():.1f}", f"{d['gm_hazards_at_cluster'][t].mean():.1f}",
            f"{d['duration'][t].mean():.0f} s"]))
print()
print("Ti le thoat theo khoi 10 the he (40 the he dau):")
for chan, pre in WORLDS:
    for m in ["random", "stop", "drama"]:
        p = os.path.join(root, f"{pre}{m}", "metrics.csv")
        if os.path.exists(p):
            e = load(p)["escape"][:40]
            print(f"  {chan} s {m:7s}: " + "  ".join(f"{e[i:i + 10].mean():.2f}" for i in range(0, len(e), 10)))
