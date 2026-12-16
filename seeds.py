"""Phase 4: quet seed cho tung ky nguyen, chon tran ke chuyen tot nhat, xuat replay.

Moi ky nguyen = (nguon nguoi choi, quan tro, ket qua dung voi so lieu batch). Voi moi seed: 48 nguoi choi
duoc boc NGAU NHIEN tu quan the (khong chon nguoi gioi nhat), choi tran, cham diem "dang ke" bang su kien.
Chi giu tran co ket qua giong da so cua ky nguyen do (khong trai voi batch).

  python seeds.py --sources sources.json --seeds 60 --out story
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from arena.config import load_config
from arena.fast import EV_NAMES, GENE_ACCEPT, GENOME, FastArena

EV = {n: i for i, n in enumerate(EV_NAMES)}
_FA = None
_SRC = None


def _arena(ov):
    key = json.dumps(ov or {}, sort_keys=True)
    if key not in _FA:
        _FA[key] = FastArena(load_config(overrides=ov or None))
    return _FA[key]


def _init(src):
    global _FA, _SRC
    _FA = {}
    _SRC = src


def load_players(spec):
    if spec == "random_init":
        rng = np.random.default_rng(0)
        pop = rng.normal(0, 0.3, (480, GENOME))
        pop[:, GENE_ACCEPT] = rng.uniform(-0.3, 0.8, 480)
        return pop
    path, key = (spec.split("#") + ["pop"])[:2]
    d = np.load(path)
    return np.asarray(d[key] if hasattr(d, "files") else d, dtype=np.float64)


def load_gm(spec):
    if spec is None:
        return None
    path, key, idx = spec.split("#")
    return np.asarray(np.load(path)[key][int(idx)], dtype=np.float64)


def winnable(cfg, arena_seed):
    """False neu co thap nam sau trong ho (khong ai dung du gan de thao tac) -> tran khong the thoat."""
    from arena.world import World
    w = World(cfg, seed=arena_seed)
    d = np.hypot(*(w.tower_pos - w.lake[:2]).T)
    return bool((d >= w.lake[2] - cfg["towers"]["work_radius"]).all())


def features(r):
    E = r["events"]
    k = E[:, 1].astype(int)
    w = r["chan_time"] > 5
    el = E[k == EV["eliminated"]]
    vic = el[:, 2].astype(int)
    cause = el[:, 4].astype(int)
    killed = el[:, 3] >= 0
    bet = E[k == EV["betrayal"]]
    bflag = bet[:, 4].astype(int) if len(bet) else np.zeros(0, int)
    td = E[k == EV["tower_down"]]
    hits = E[k == EV["hit"]]
    hflag = hits[:, 5].astype(int) if len(hits) else np.zeros(0, int)
    cd = 10.0
    f = {
        "outcome": r["outcome"], "duration": float(r["duration"]),
        "workers": int(w.sum()), "towers_down": int(len(td)),
        "last_tower_t": float(td[:, 0].max()) if len(td) else -1.0,
        "alliances": int((k == EV["alliance"]).sum()),
        "betrayals": int(len(bet)), "bet_asleep": int((bflag & 1 > 0).sum()),
        "bet_tower": int((bflag & 2 > 0).sum()),
        "first_betrayal_t": float(bet[:, 0].min()) if len(bet) else -1.0,
        "elims": int(len(el)), "elims_60s": int((el[:, 0] < cd + 60).sum()),
        "w_dead_zone": int(((cause == 1) & ~killed & np.isin(vic, np.where(w)[0])).sum()),
        "w_dead_hazard": int(((cause == 2) & ~killed & np.isin(vic, np.where(w)[0])).sum()),
        "w_killed": int((killed & np.isin(vic, np.where(w)[0])).sum()),
        "hits_on_workers": int((hflag & 2 > 0).sum()),
        "guarded_hits": int((hflag & 16 > 0).sum()),
        "rushed": int(r["rushed"].sum()),
        "gm_hazards": int((k == EV["gm_hazard"]).sum()), "gm_drops": int((k == EV["gm_drop"]).sum()),
        "repairs": int((k == EV["gm_repair"]).sum()),
    }
    return f


# diem "dang ke" cho tung loai canh (chi so sanh giua cac seed cung ky nguyen)
SCORE = {
    "chaos": lambda f: 2 * f["elims_60s"] + f["w_dead_hazard"] + 0.5 * f["rushed"] - 0.3 * f["towers_down"],
    "alliance": lambda f: 6 * min(f["bet_asleep"], 2) + 0.1 * f["alliances"] + (3 if f["outcome"] == "escape" else 0),
    "overthrow": lambda f: 1.5 * f["hits_on_workers"] + 2 * f["guarded_hits"] + 0.05 * f["workers"],
    "freerider": lambda f: -abs(f["workers"] - 4) + 2 * f["towers_down"] + 0.5 * f["bet_asleep"],
    "stall": lambda f: 3 * f["w_dead_zone"] + f["w_killed"] + 2 * f["towers_down"],
    "fire": lambda f: 2 * f["w_dead_hazard"] + 2 * f["towers_down"],
    "endure": lambda f: 2 * f["w_dead_hazard"] + f["hits_on_workers"],
    "prison": lambda f: 0.2 * f["alliances"] + 0.5 * f["rushed"] - 3 * f["betrayals"],
    "traitors": lambda f: f["betrayals"] + 2 * f["bet_asleep"],
    "twist": lambda f: f["w_dead_hazard"] + f["hits_on_workers"] + f["gm_hazards"] * 0.2,
    "finale": lambda f: 8 * min(f["bet_tower"], 2) + 3 * f["towers_down"] + 2 * f["bet_asleep"]
    + (4 if f["outcome"] == "escape" else 0),
}


def _job(a):
    era, seed = a
    s = _SRC[era]
    pop = _SRC["_pops"][s["players"]]
    gm = _SRC["_gms"].get(s.get("gm"))
    idx = np.random.default_rng(seed).choice(len(pop), 48, replace=False)
    r = _arena(s.get("set")).play(pop[idx], 1000 + seed, gm_genome=gm)
    return era, seed, features(r)


def export(cfg, pop, gm, seed, out, meta):
    fa = FastArena(cfg)
    idx = np.random.default_rng(seed).choice(len(pop), 48, replace=False)
    r = fa.play(pop[idx], 1000 + seed, record=True, gm_genome=gm)
    L = r["layout"]
    np.savez_compressed(out, **{k: v for k, v in r.items() if isinstance(v, np.ndarray)},
                        forests=L["forests"], springs=L["springs"], food_pos=L["food_pos"],
                        tower_pos=L["tower_pos"], camp=L["camp"], seed=1000 + seed, gen=meta.get("gen", -1),
                        outcome=r["outcome"], lake=np.array([cfg["map"]["lake"]["x"], cfg["map"]["lake"]["y"],
                                                             cfg["map"]["lake"]["r"]]),
                        size=cfg["map"]["size"], dome_r=cfg["map"]["dome_radius"],
                        countdown=cfg["start"]["countdown"], daylen=cfg["sim"]["day_length"],
                        nightlen=cfg["sim"]["night_length"], unlock=cfg["towers"]["unlock_time"],
                        meta=json.dumps(meta, ensure_ascii=False))
    return features(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="sources.json")
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    ap.add_argument("--out", default="story")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src = json.load(open(a.sources, encoding="utf-8"))
    eras = [e for e in src["eras"] if not a.only or e["id"] in a.only]
    pops = {e["players"]: load_players(e["players"]) for e in eras}
    gms = {e["gm"]: load_gm(e["gm"]) for e in eras if e.get("gm")}
    shared = {e["id"]: e for e in eras}
    shared["_pops"], shared["_gms"] = pops, gms
    cfg0 = load_config()
    good = [s for s in range(a.seeds * 2) if winnable(cfg0, 1000 + s)][: a.seeds]
    print(f"Bo {a.seeds * 2 - len([s for s in range(a.seeds * 2) if winnable(cfg0, 1000 + s)])}/{a.seeds * 2} "
          f"seed co thap nam trong ho; dung {len(good)} seed con lai", flush=True)
    tasks = [(e["id"], s) for e in eras for s in good]
    FastArena(load_config()).play(next(iter(pops.values()))[:48], 0)
    with ProcessPoolExecutor(max_workers=max(1, min(60, a.workers)), initializer=_init, initargs=(shared,)) as ex:
        res = list(ex.map(_job, tasks, chunksize=2))
    report = []
    for e in eras:
        R = [(s, f) for era, s, f in res if era == e["id"]]
        outs = [f["outcome"] for _, f in R]
        share = {o: outs.count(o) / len(outs) for o in set(outs)}
        want = e.get("outcome") or max(share, key=share.get)
        ok = [(SCORE[e["score"]](f), s, f) for s, f in R
              if (f["outcome"] != "escape" if want == "fail" else f["outcome"] == want)]
        ok.sort(key=lambda x: -x[0])
        pick = ok[: e.get("keep", 2)]
        for rank, (sc, s, f) in enumerate(pick):
            out = os.path.join(a.out, f"{e['id']}_s{s}.npz")
            cfg = load_config(overrides=e.get("set") or None)
            meta = {"era": e["id"], "title": e["title"], "players": e["players"], "gm": e.get("gm"),
                    "set": e.get("set") or {},
                    "seed_pick": s, "arena_seed": 1000 + s, "score": round(sc, 2)}
            export(cfg, pops[e["players"]], gms.get(e.get("gm")), s, out, meta)
        means = {k: round(float(np.mean([f[k] for _, f in R])), 2) for k in R[0][1] if k != "outcome"}
        report.append({"era": e["id"], "title": e["title"], "n": len(R), "outcome_share": share, "want": want,
                       "means": means, "picked": [{"seed": s, "score": round(sc, 2), **f} for sc, s, f in pick]})
        print(f"[{e['id']}] {e['title']}: {share} -> chon {[p[1] for p in pick]}", flush=True)
    json.dump(report, open(os.path.join(a.out, "seeds_report.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)


if __name__ == "__main__":
    main()
