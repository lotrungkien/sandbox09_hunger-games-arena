"""Chay mot loat tran bang bot luat cung va in bao cao can bang.

python run_bots.py --matches 20 --workers 8 --out results_bots
Tren Windows, so worker toi da 60 (gioi han 61 handle cua multiprocessing).
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from arena.bots import BotPolicy, assign_roles
from arena.config import load_config
from arena.world import World


def play(seed, overrides=None):
    cfg = load_config(overrides=overrides)
    rng = np.random.default_rng(seed + 10_000)
    roles = assign_roles(cfg, rng, cfg["start"]["players"])
    w = World(cfg, seed=seed, roles=roles)
    pol = BotPolicy(w)
    t0 = time.time()
    w.run_match(pol)
    ev = [e.as_dict() for e in w.events]
    return {
        "seed": seed, "outcome": w.outcome, "duration": round(w.t, 1), "wall": round(time.time() - t0, 2),
        "roles": roles, "place": w.place.tolist(), "kills": w.kills.tolist(),
        "betrayals": w.betrayals.tolist(), "rushed": w.rushed.tolist(),
        "start_item": w.start_item.tolist(), "elim_t": [None if np.isinf(x) else round(float(x), 1) for x in w.elim_t],
        "towers_down_max": int(sum(1 for e in ev if e["kind"] == "tower_down")),
        "events": ev,
    }


def summarize(res):
    roles = ["rusher", "hider", "loyal", "betrayer", "rebel"]
    lines = []
    n = len(res)
    oc = {}
    for r in res:
        oc[r["outcome"]] = oc.get(r["outcome"], 0) + 1
    lines.append(f"Tran: {n}; ket qua: {oc}")
    dur = [r["duration"] for r in res]
    lines.append(f"Do dai tran (s mo phong): trung binh {np.mean(dur):.0f}, min {min(dur):.0f}, max {max(dur):.0f}")
    lines.append(f"Thoi gian chay moi tran (s that): {np.mean([r['wall'] for r in res]):.1f}")
    # thu hang theo vai
    lines.append("Thu hang trung binh theo vai (1 = tot nhat) / ty le thang:")
    for ro in roles:
        pl, win = [], 0
        for r in res:
            for i, x in enumerate(r["roles"]):
                if x == ro:
                    pl.append(r["place"][i])
                    win += r["place"][i] == 1
        cnt = sum(1 for r in res for x in r["roles"] if x == ro)
        lines.append(f"  {ro:9s} hang TB {np.mean(pl):5.1f}   thang {win}/{cnt}")
    # mo man
    rush_place, flee_place = [], []
    first_min_elims = []
    for r in res:
        cd = 10
        first_min_elims.append(sum(1 for e in r["events"] if e["kind"] == "eliminated" and e["t"] < cd + 60))
        for i in range(len(r["roles"])):
            (rush_place if r["rushed"][i] else flee_place).append(r["place"][i])
    lines.append(f"Man xuat phat: lao vao kho {len(rush_place)} luot, hang TB {np.mean(rush_place):.1f}; "
                 f"chay tron {len(flee_place)} luot, hang TB {np.mean(flee_place):.1f}")
    lines.append(f"Bi loai trong 60 s dau: TB {np.mean(first_min_elims):.1f} nguoi/tran")
    # su kien
    def count(kind):
        return np.mean([sum(1 for e in r["events"] if e["kind"] == kind) for r in res])
    lines.append(f"Moi tran TB: lien minh moi {count('alliance'):.1f}, phan boi {count('betrayal'):.1f}, "
                 f"thap bi tat {count('tower_down'):.2f}, quan tro sua thap {count('gm_repair'):.2f}")
    bet_sleep = np.mean([sum(1 for e in r["events"] if e["kind"] == "betrayal" and e.get("asleep")) for r in res])
    bet_tower = np.mean([sum(1 for e in r["events"] if e["kind"] == "betrayal" and e.get("at_tower")) for r in res])
    lines.append(f"  trong do phan boi luc dang ngu {bet_sleep:.1f}, luc dang thao tac thap {bet_tower:.1f}")
    causes = {}
    for r in res:
        for e in r["events"]:
            if e["kind"] == "eliminated":
                causes[e["cause"]] = causes.get(e["cause"], 0) + 1
    lines.append(f"Nguyen nhan bi loai (tong): {causes}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default="results_bots")
    a = ap.parse_args()
    workers = max(1, min(60, a.workers))
    os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.matches))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(play, seeds))
    for r in res:
        with open(os.path.join(a.out, f"match_{r['seed']:04d}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f)
    rep = summarize(res)
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(rep)
    print(rep)
    print(f"Tong thoi gian: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
