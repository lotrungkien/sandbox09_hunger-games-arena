"""Quay mot tran bot thanh video 2D nhin tu tren xuong de kiem tra luat.

python render_match.py --seed 3 --out match_seed3.mp4
python render_match.py --seed 203 --mix coop --out match_coop.mp4
Man mo dau (70 s dau) quay cham, phan con lai tua nhanh.
"""
import argparse

import numpy as np

from arena.bots import BotPolicy, assign_roles
from arena.config import load_config
from arena.viewer import Viewer
from arena.world import World

MIXES = {"coop": {"bots.rusher": 0, "bots.hider": 0, "bots.loyal": 24, "bots.betrayer": 0, "bots.rebel": 24}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mix", default=None)
    ap.add_argument("--out", default="match.mp4")
    a = ap.parse_args()
    cfg = load_config(overrides=MIXES.get(a.mix))
    rng = np.random.default_rng(a.seed + 10_000)      # giong run_bots de tran y het
    roles = assign_roles(cfg, rng, cfg["start"]["players"])
    w = World(cfg, seed=a.seed, roles=roles)
    pol = BotPolicy(w)
    v = Viewer(w, a.out, fps=20)
    di = cfg["sim"]["decision_interval"]
    next_frame = 0.0
    while not w.over:
        if w.t >= w.next_decision - 1e-9:
            pol(w)
            w.next_decision = w.t + di
        w.step()
        if w.t >= next_frame - 1e-9:
            v.frame()
            next_frame += 0.25 if w.t < 70 else 3.0     # mo dau ~5x, sau do ~60x toc do that
    for _ in range(40):
        v.frame()
    v.close()
    print(a.out, w.outcome, round(w.t), "s")


if __name__ == "__main__":
    main()
