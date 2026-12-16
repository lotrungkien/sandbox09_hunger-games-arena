"""Phase 2: nguoi choi va quan tro tien hoa song song.

Ba dieu kien, cung diem xuat phat (quan the nguoi choi the he 924 cua phase 1 ban 2) va cung seed:
  --gm random : quan tro ngau nhien (doi chung, giong phase 1)
  --gm drama  : quan tro hoc tao kich tinh (phan boi, danh vao nhom pha thap, thap bi tat) va bi phat khi
                mai vom sap
  --gm stop   : quan tro hoc ngan nguoi choi thoat ra
Quan tro hoc duoc co cung ngan sach voi quan tro ngau nhien (tha do <= 1 lan/100 s, hiem hoa <= 1 lan/150 s,
sua thap <= 1 lan/200 s): no chi khac o cho nao va luc nao.

  python phase2.py --gm drama --init gen_0924.npz --gens 300 --workers 60 --out runs/phase2_drama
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
from arena.fast import (EV_BETRAY, EV_ELIM, EV_ESCAPE, EV_REPAIR, EV_TDOWN, EV_ALLY, GENE_ACCEPT, GENOME,
                        GM_GENOME, GS_NAMES, FastArena)

_ARENA = None


def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        if v in ("true", "True"):
            v = True
        elif v in ("false", "False"):
            v = False
        out[k] = v
    return out


def _init_worker(overrides=None):
    global _ARENA
    _ARENA = FastArena(load_config(overrides=overrides))


def _play(args):
    genomes, seed, gm = args
    r = _ARENA.play(genomes, seed, gm_genome=gm)
    n_ = len(genomes)
    place = r["place"]
    sc = player_scores(r, _ARENA.cfg)
    esc = r["outcome"] == "escape"
    E = r["events"]
    k = E[:, 1].astype(int) if len(E) else np.zeros(0, int)
    cd = _ARENA.cfg["start"]["countdown"]
    bet = E[k == EV_BETRAY] if len(E) else E
    gs = r["gm_stats"]
    summ = {
        "outcome": r["outcome"], "duration": r["duration"], "escape": int(esc),
        "alliances": int((k == EV_ALLY).sum()), "betrayals": int((k == EV_BETRAY).sum()),
        "bet_asleep": int((bet[:, 4].astype(int) & 1).sum()) if len(bet) else 0,
        "bet_tower": int(((bet[:, 4].astype(int) & 2) > 0).sum()) if len(bet) else 0,
        "towers_down": int((k == EV_TDOWN).sum()), "repairs": int((k == EV_REPAIR).sum()),
        "early_elims": int(((k == EV_ELIM) & (E[:, 0] < cd + 300)).sum()) if len(E) else 0,
        "rushed": int(r["rushed"].sum()), "chan_time": float(r["chan_time"].sum()),
        "workers": int((r["chan_time"] > 5).sum()),
    }
    for j, nm in enumerate(GS_NAMES):
        summ["gm_" + nm] = float(gs[j])
    return sc, r["rushed"].copy(), summ


def gm_fitness(mode, s):
    early = max(0, s["early_elims"] - 6)
    if mode == "drama":
        return s["betrayals"] + 0.25 * s["gm_tower_hits"] + 0.5 * s["towers_down"] - 5.0 * s["escape"] - 0.5 * early
    if mode == "stop":
        return -10.0 * s["escape"] - 1.0 * s["towers_down"] - 0.5 * early
    return 0.0


def evolve(pop, fit, rng, elite, sigma, clip_accept=False):
    P = len(pop)
    G = pop.shape[1]
    idx = np.argsort(-fit)
    n_el = max(1, int(elite * P))
    out = [pop[idx[:n_el]].copy()]
    kids = []
    while len(kids) < P - n_el:
        c1 = rng.choice(P, min(4, P), replace=False)
        c2 = rng.choice(P, min(4, P), replace=False)
        p1 = pop[c1[np.argmax(fit[c1])]]
        p2 = pop[c2[np.argmax(fit[c2])]]
        child = np.where(rng.random(G) < 0.5, p1, p2)
        child = child + rng.normal(0, sigma, G) * (rng.random(G) < 0.2)
        if clip_accept:
            child[GENE_ACCEPT] = np.clip(child[GENE_ACCEPT], -1, 1)
        kids.append(child)
    out.append(np.array(kids))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gm", required=True, choices=["random", "drama", "stop"])
    ap.add_argument("--init", required=True, help="checkpoint nguoi choi (vd gen_0924.npz cua phase 1 ban 2)")
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--arenas", type=int, default=60)
    ap.add_argument("--gm_pop", type=int, default=20)
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    ap.add_argument("--sigma", type=float, default=0.04)
    ap.add_argument("--gm_sigma", type=float, default=0.08)
    ap.add_argument("--elite", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--ckpt_every", type=int, default=25)
    ap.add_argument("--ckpt_early", type=int, default=0, help="luu checkpoint moi the he trong N the he dau")
    ap.add_argument("--contrib", action="store_true", help="luat 2b: chi nguoi gop tay pha thap moi duoc thoat")
    ap.add_argument("--set", nargs="*", default=[], help="ghi de config, vd scoring.contrib_min=15")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    workers = max(1, min(60, a.workers))
    ov = _parse_set(a.set)
    if a.contrib:
        ov["scoring.contrib_rule"] = True
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    n = 48
    gen0 = 0
    if a.resume:
        ck = np.load(a.resume)
        pop, gm_pop, gen0 = ck["pop"].astype(np.float64), ck["gm_pop"], int(ck["gen"]) + 1
    else:
        pop = np.load(a.init)["pop"].astype(np.float64)
        gm_pop = rng.normal(0, 0.5, (a.gm_pop, GM_GENOME))
    assert pop.shape[1] == GENOME, "checkpoint khong khop bo nao hien tai"
    P = len(pop)
    Q = len(gm_pop)
    with open(os.path.join(a.out, "args.json"), "w") as f:  # noqa
        json.dump(vars(a), f, indent=2)
    mpath = os.path.join(a.out, "metrics.csv")
    new_file = not (a.resume and os.path.exists(mpath))
    mf = open(mpath, "w" if new_file else "a", newline="", encoding="utf-8")
    cols = ["gen", "fit_mean", "escape", "last_standing", "timeout", "duration", "alliances", "betrayals",
            "bet_asleep", "bet_tower", "towers_down", "repairs", "workers", "early_elims", "rush_rate", "chan_time",
            "gm_fit_mean", "gm_fit_best"] + ["gm_" + nm for nm in GS_NAMES] + ["secs"]
    wr = csv.writer(mf)
    if new_file:
        wr.writerow(cols)
    print("Bien dich engine...")
    FastArena(load_config(overrides=ov)).play(pop[:n], 0, gm_genome=gm_pop[0])
    gm_hist, gm_hist_gen = [], []
    ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(ov,))
    try:
        for g in range(gen0, a.gens):
            t0 = time.time()
            slots = [rng.permutation(P) for _ in range(int(np.ceil(a.arenas * n / P)))]
            order = np.concatenate(slots)[: a.arenas * n].reshape(a.arenas, n)
            gm_order = np.concatenate([rng.permutation(Q) for _ in range(int(np.ceil(a.arenas / Q)))])[: a.arenas]
            seeds = [int(g * 100_003 + k * 7 + a.seed * 1_000_003 + 555) % (2 ** 31) for k in range(a.arenas)]
            tasks = [(pop[order[k]], seeds[k], None if a.gm == "random" else gm_pop[gm_order[k]])
                     for k in range(a.arenas)]
            results = list(ex.map(_play, tasks, chunksize=1))
            fs, fc = np.zeros(P), np.zeros(P)
            gfs, gfc = np.zeros(Q), np.zeros(Q)
            agg = {}
            oc = {"last_standing": 0, "escape": 0, "timeout": 0, "none_left": 0}
            for k, (sc, rushed, s) in enumerate(results):
                np.add.at(fs, order[k], sc)
                np.add.at(fc, order[k], 1)
                gfs[gm_order[k]] += gm_fitness(a.gm, s)
                gfc[gm_order[k]] += 1
                oc[s["outcome"]] = oc.get(s["outcome"], 0) + 1
                for c, v in s.items():
                    if c != "outcome":
                        agg[c] = agg.get(c, 0.0) + v
            fit = fs / np.maximum(fc, 1)
            gfit = np.where(gfc > 0, gfs / np.maximum(gfc, 1), -1e9)
            A = a.arenas
            row = [g, round(fit.mean(), 4), oc["escape"] / A, oc["last_standing"] / A, oc["timeout"] / A,
                   round(agg["duration"] / A, 1), round(agg["alliances"] / A, 2), round(agg["betrayals"] / A, 2),
                   round(agg["bet_asleep"] / A, 2), round(agg["bet_tower"] / A, 2),
                   round(agg["towers_down"] / A, 2), round(agg["repairs"] / A, 2), round(agg["workers"] / A, 2),
                   round(agg["early_elims"] / A, 2), round(agg["rushed"] / (A * n), 3),
                   round(agg["chan_time"] / A, 1), round(float(gfit[gfc > 0].mean()), 3),
                   round(float(gfit.max()), 3)] + [round(agg["gm_" + nm] / A, 2) for nm in GS_NAMES] + \
                [round(time.time() - t0, 1)]
            wr.writerow(row)
            mf.flush()
            print(" ".join(f"{c}={v}" for c, v in zip(cols, row)))
            gm_hist.append(gm_pop[int(np.argmax(gfit))].copy())
            gm_hist_gen.append(g)
            if (g + 1) % a.ckpt_every == 0 or g == a.gens - 1 or g == gen0 or g < a.ckpt_early:
                np.savez_compressed(os.path.join(a.out, "checkpoints", f"gen_{g:04d}.npz"), pop=pop.astype(np.float32), fit=fit,
                                    gm_pop=gm_pop, gm_fit=gfit, gen=g)
                if a.gm != "random":   # quan tro tot nhat cua MOI the he (nhe, de xem no doi chien thuat luc nao)
                    hp = os.path.join(a.out, "gm_history.npz")
                    old_g, old_b = [], []
                    if os.path.exists(hp) and g == gen0:
                        h = np.load(hp)
                        keep = h["gen"] < gen0
                        old_g, old_b = list(h["gen"][keep]), list(h["best"][keep])
                        gm_hist[:0], gm_hist_gen[:0] = old_b, old_g
                    np.savez_compressed(hp, gen=np.array(gm_hist_gen), best=np.array(gm_hist))
            pop = evolve(pop, fit, rng, a.elite, a.sigma, clip_accept=True)
            if a.gm != "random":
                gm_pop = evolve(gm_pop, gfit, rng, 0.2, a.gm_sigma)
    finally:
        ex.shutdown()
        mf.close()
    print("Xong.")


if __name__ == "__main__":
    main()
