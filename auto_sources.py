"""Lap danh sach ky nguyen ke chuyen cho mot "the gioi" (mot thoi gian thao tac thap).

  python auto_sources.py runs pha45_ 45 sources_w45.json        (the gioi 45 s)
  python auto_sources.py runs phase2b2_ 30 sources_w30.json --base   (the gioi 30 s + cac canh chung)

Tim the he sup cua moi dieu kien (TB 10 the he < 10% thoat), lay nguoi choi o checkpoint truoc do va
quan tro tot nhat luc do de dung canh "quan tro ra don".
"""
import csv
import glob
import json
import os
import sys

import numpy as np

root, prefix, chan, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
base = "--base" in sys.argv
P1 = "story_src/p949.npy"
START = "gen_0924.npz"
W = f"w{chan}"
SET = {"towers.channel_time": chan}


def metrics(m):
    p = os.path.join(root, f"{prefix}{m}", "metrics.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def ckpts(m):
    fs = sorted(glob.glob(os.path.join(root, f"{prefix}{m}", "checkpoints", "gen_*.npz")))
    return {int(os.path.basename(f)[4:8]): f for f in fs}


def roll(d):
    n = min(10, len(d["escape"]))
    return np.convolve(d["escape"], np.ones(n) / n, mode="valid"), n - 1


def collapse(d):
    r, off = roll(d)
    idx = np.where(r < 0.10)[0]
    return int(d["gen"][idx[0] + off]) if len(idx) else None


eras = []
if base:
    eras += [
        dict(id="c01_chaos", title="The he 0: hon loan", players="random_init", score="chaos"),
        dict(id="c02_alliance", title="Lien minh va phan boi luc ngu", players=START, score="alliance",
             outcome="escape"),
        dict(id="c03_overthrow", title="Lan lat do dau tien", players=START, score="overthrow", outcome="escape"),
    ]
    if os.path.exists(P1):
        eras.append(dict(id="c04_freerider", title="Ke an theo: noi day chet (phase 1)", players=P1,
                         score="freerider"))
print(f"=== The gioi {chan} s ({root}/{prefix}*) ===")
# cung bo nao the he 924 trong the gioi nay, quan tro ngau nhien
eras.append(dict(id=f"{W}_a_start", title=f"The gioi {chan} s: nguoi noi day goc, quan tro ngau nhien",
                 players=START, score="overthrow", set=SET))
for m in ["random", "stop", "drama"]:
    d = metrics(m)
    if d is None:
        print(f"{m}: chua co ket qua")
        continue
    ck = ckpts(m)
    if not ck:
        print(f"{m}: khong co checkpoint")
        continue
    last = max(ck)
    c = collapse(d)
    print(f"{m}: the he sup = {c if c is not None else 'khong sup'}; thoat 10 the he dau = "
          f"{d['escape'][:10].mean():.2f}; 50 the he cuoi = {d['escape'][-50:].mean():.2f}")
    if m == "random":
        eras.append(dict(id=f"{W}_b_random_end", title=f"The gioi {chan} s, quan tro ngau nhien, the he {last}",
                         players=ck[last], score="overthrow", set=SET))
        continue
    gmh = os.path.join(root, f"{prefix}{m}", "gm_history.npz")
    if c is None:
        r, off = roll(d)
        g_hit = int(d["gen"][int(np.argmin(r)) + off])
    else:
        g_hit = max(0, c - 5)
    before = [g for g in ck if g <= g_hit - 5] or [min(ck)]
    pg = max(before)
    eras.append(dict(id=f"{W}_c_{m}_attack",
                     title=f"The gioi {chan} s: quan tro {m} ra don (nguoi choi {pg}, quan tro {g_hit})",
                     players=ck[pg], gm=f"{gmh}#best#{g_hit}", score="fire", outcome="fail", keep=3, set=SET))
    eras.append(dict(id=f"{W}_d_{m}_vs_origin", title=f"The gioi {chan} s: quan tro {m} {last} gap nguoi noi day goc",
                     players=START, gm=f"{gmh}#best#{last}", score="twist", set=SET))
    eras.append(dict(id=f"{W}_e_{m}_after", title=f"The gioi {chan} s, {m}, the he {last}", players=ck[last],
                     gm=f"{gmh}#best#{last}", score="prison" if m == "stop" else "traitors", set=SET))
    print(f"   -> canh ra don: nguoi choi the he {pg} vs quan tro the he {g_hit}")
json.dump({"eras": eras}, open(out, "w", encoding="utf-8"), indent=1)
print(f"Da ghi {out} ({len(eras)} ky nguyen)")
