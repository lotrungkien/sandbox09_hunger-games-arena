"""Phase 1: tien hoa bo nao nguoi choi (thuat toan di truyen), quan tro ngau nhien.

Vi du:
  python phase1.py --gens 600 --pop 288 --arenas 36 --workers 60 --out runs/phase1
  python phase1.py --resume runs/phase1/checkpoints/gen_0300.npz --gens 600 --out runs/phase1

Moi the he: chia quan the thanh cac dau truong 48 nguoi, choi, cham diem theo
thu hang cuoi (thang mot minh = 1.0; thoat ra = scoring.escape_score cho moi
nguoi con song), giu lai nhom tot nhat, lai ghep, dot bien.
"""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from arena.config import load_config
from arena.scoring import player_scores
from arena.fast import (EV_ALLY, EV_BETRAY, EV_ELIM, EV_ESCAPE, EV_HIT, EV_REPAIR, EV_TDOWN, GENE_ACCEPT, GENOME,
                        FastArena)

_ARENA = None


def _init_worker(overrides):
    global _ARENA
    _ARENA = FastArena(load_config(overrides=overrides))


def _play(args):
    genomes, seed = args
    r = _ARENA.play(genomes, seed)
    n_ = len(genomes)
    E = r["events"]
    k = E[:, 1].astype(int) if len(E) else np.zeros(0, int)
    cd = _ARENA.cfg["start"]["countdown"]
    bet = E[k == EV_BETRAY] if len(E) else E
    summ = {
        "outcome": r["outcome"], "duration": r["duration"],
        "alliances": int((k == EV_ALLY).sum()), "betrayals": int((k == EV_BETRAY).sum()),
        "bet_asleep": int((bet[:, 4].astype(int) & 1).sum()) if len(bet) else 0,
        "bet_tower": int(((bet[:, 4].astype(int) & 2) > 0).sum()) if len(bet) else 0,
        "towers_down": int((k == EV_TDOWN).sum()), "repairs": int((k == EV_REPAIR).sum()),
        "escape_survivors": int(E[k == EV_ESCAPE][0, 4]) if (k == EV_ESCAPE).any() else 0,
        "hits": int((k == EV_HIT).sum()),
        "elim_first60": int(((k == EV_ELIM) & (E[:, 0] < cd + 60)).sum()) if len(E) else 0,
        "rushed": int(r["rushed"].sum()), "chan_time": float(r["chan_time"].sum()),
    }
    place = r["place"].copy()
    sc = player_scores(r, _ARENA.cfg)
    return sc, r["rushed"].copy(), r["tdowns"].copy(), summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=600)
    ap.add_argument("--pop", type=int, default=288)
    ap.add_argument("--arenas", type=int, default=36, help="so dau truong moi the he (pop*matches/48)")
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    ap.add_argument("--sigma", type=float, default=0.04)
    ap.add_argument("--elite", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--curriculum", action="store_true",
                    help="bac thang: 2 thap/1 nguoi/10 s -> 3 thap/2 nguoi/20 s -> luat that co thuong -> luat that")
    ap.add_argument("--curriculum_gens", type=int, nargs=3, default=[150, 300, 450],
                    help="the he ket thuc bac 1, 2, 3")
    ap.add_argument("--shaping", type=float, default=0.15,
                    help="chi trong bac thang huan luyen: cong diem cho moi thap nguoi do gop tay tat (bac 3; bac 1-2 dung 0.3)")
    ap.add_argument("--ckpt_every", type=int, default=25)
    ap.add_argument("--contrib", action="store_true", help="luat 2b: chi nguoi gop tay pha thap moi duoc thoat")
    ap.add_argument("--init", default=None, help="khoi tao quan the tu checkpoint (khong tiep tuc dem the he)")
    ap.add_argument("--out", default="runs/phase1")
    a = ap.parse_args()
    workers = max(1, min(60, a.workers))         # gioi han 61 handle cua Windows
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    n = 48
    gen0 = 0
    if a.resume:
        ck = np.load(a.resume)
        pop = ck["pop"]
        gen0 = int(ck["gen"]) + 1
        print(f"Tiep tuc tu the he {gen0}, quan the {len(pop)}")
    elif a.init:
        pop = np.load(a.init)["pop"]
    else:
        pop = rng.normal(0, 0.3, (a.pop, GENOME))
        pop[:, GENE_ACCEPT] = rng.uniform(-0.3, 0.8, a.pop)
    P = len(pop)
    metrics_path = os.path.join(a.out, "metrics.csv")
    new_file = not os.path.exists(metrics_path) or not a.resume
    mf = open(metrics_path, "w" if new_file else "a", newline="", encoding="utf-8")
    cols = ["gen", "stage", "fit_mean", "fit_best", "last_standing", "escape", "timeout", "duration",
            "alliances", "betrayals", "bet_asleep", "bet_tower", "towers_down", "repairs", "hits", "elim_first60",
            "rush_rate", "rush_fit", "flee_fit", "chan_time", "accept_gene", "secs"]
    wr = csv.writer(mf)
    if new_file:
        wr.writerow(cols)
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    def stage_overrides(g):
        ov, stg = _stage(g)
        if a.contrib:
            ov = dict(ov, **{"scoring.contrib_rule": True})
        return ov, stg

    def _stage(g):
        if not a.curriculum:
            return {}, 0
        c1, c2, c3 = a.curriculum_gens
        if g < c1:      # hoc ky nang ca nhan: tim thap va thao tac
            return {"towers.count": 2, "towers.workers_needed": 1, "towers.channel_time": 10}, 1
        if g < c2:      # bat dau can phoi hop
            return {"towers.count": 3, "towers.workers_needed": 2, "towers.channel_time": 20}, 2
        if g < c3:      # luat that, van con diem thuong nho
            return {}, 3
        return {}, 0

    # bien dich Numba mot lan truoc khi mo cac tien trinh con
    print("Bien dich engine...")
    FastArena(load_config()).play(pop[:n], 0)
    ex, cur_stage = None, None
    try:
        for g in range(gen0, a.gens):
            t0 = time.time()
            ov, stg = stage_overrides(g)
            if stg != cur_stage:
                if ex:
                    ex.shutdown()
                ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(ov,))
                cur_stage = stg
            # chia quan the vao cac dau truong
            slots = []
            for _ in range(int(np.ceil(a.arenas * n / P))):
                slots.append(rng.permutation(P))
            order = np.concatenate(slots)[: a.arenas * n].reshape(a.arenas, n)
            seeds = [int(g * 100_003 + k * 7 + a.seed * 1_000_003) % (2 ** 31) for k in range(a.arenas)]
            tasks = [(pop[order[k]], seeds[k]) for k in range(a.arenas)]
            results = list(ex.map(_play, tasks, chunksize=1))
            fit_sum = np.zeros(P)
            fit_cnt = np.zeros(P)
            rush_s, flee_s = [], []
            agg = {c: 0.0 for c in ["duration", "alliances", "betrayals", "bet_asleep", "bet_tower", "towers_down",
                                    "repairs", "hits", "elim_first60", "rushed", "chan_time"]}
            oc = {"last_standing": 0, "escape": 0, "timeout": 0, "none_left": 0}
            shaping = {0: 0.0, 1: 0.3, 2: 0.3, 3: a.shaping}[stg]
            for k, (sc0, rushed, tdowns, s) in enumerate(results):
                sc = sc0 + shaping * tdowns
                np.add.at(fit_sum, order[k], sc)
                np.add.at(fit_cnt, order[k], 1)
                rush_s += list(sc[rushed])
                flee_s += list(sc[~rushed])
                oc[s["outcome"]] = oc.get(s["outcome"], 0) + 1
                for c in agg:
                    agg[c] += s[c]
            fit = np.where(fit_cnt > 0, fit_sum / np.maximum(fit_cnt, 1), 0.0)
            A = a.arenas
            row = [g, stg, round(fit.mean(), 4), round(fit.max(), 4), oc["last_standing"] / A, oc["escape"] / A,
                   oc["timeout"] / A, round(agg["duration"] / A, 1), round(agg["alliances"] / A, 2),
                   round(agg["betrayals"] / A, 2), round(agg["bet_asleep"] / A, 2), round(agg["bet_tower"] / A, 2),
                   round(agg["towers_down"] / A, 2), round(agg["repairs"] / A, 2), round(agg["hits"] / A, 1),
                   round(agg["elim_first60"] / A, 2), round(agg["rushed"] / (A * n), 3),
                   round(float(np.mean(rush_s)) if rush_s else 0, 3), round(float(np.mean(flee_s)) if flee_s else 0, 3),
                   round(agg["chan_time"] / A, 1), round(float(pop[:, GENE_ACCEPT].mean()), 3),
                   round(time.time() - t0, 1)]
            wr.writerow(row)
            mf.flush()
            print(" ".join(f"{c}={v}" for c, v in zip(cols, row)))
            # ---------- chon loc, lai ghep, dot bien
            idx = np.argsort(-fit)
            n_el = max(1, int(a.elite * P))
            newpop = [pop[idx[:n_el]].copy()]
            sig = a.sigma
            kids = []
            while len(kids) < P - n_el:
                c1 = rng.choice(P, 4, replace=False)
                c2 = rng.choice(P, 4, replace=False)
                p1 = pop[c1[np.argmax(fit[c1])]]
                p2 = pop[c2[np.argmax(fit[c2])]]
                mask = rng.random(GENOME) < 0.5
                child = np.where(mask, p1, p2)
                child = child + rng.normal(0, sig, GENOME) * (rng.random(GENOME) < 0.2)
                child[GENE_ACCEPT] = np.clip(child[GENE_ACCEPT], -1, 1)
                kids.append(child)
            newpop.append(np.array(kids))
            if (g + 1) % a.ckpt_every == 0 or g == a.gens - 1:
                np.savez_compressed(os.path.join(a.out, "checkpoints", f"gen_{g:04d}.npz"), pop=pop, fit=fit, gen=g)
            pop = np.concatenate(newpop)
    finally:
        if ex:
            ex.shutdown()
        mf.close()
    print("Xong.")


if __name__ == "__main__":
    main()
