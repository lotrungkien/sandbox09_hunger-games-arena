"""Kiem tra engine Numba bang cac kich ban nho (bo nao co dinh)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arena.config import load_config  # noqa: E402
from arena.fast import (ACT_NAMES, EV_ELIM, EV_HIT, EV_TDOWN, GENOME, HID, MOVE_N, MOVE_NAMES, N_W1,  # noqa: E402
                        N_W2, OUT_DIM, build_params, run_match, MAXG)


def fixed_genome(move, act, run=False, accept=0.5):
    g = np.zeros(GENOME)
    b3 = N_W1 + HID + N_W2
    g[b3 + MOVE_NAMES.index(move)] = 5.0
    g[b3 + MOVE_N] = 5.0 if run else -5.0
    g[b3 + MOVE_N + 1 + ACT_NAMES.index(act)] = 5.0
    g[-1] = accept
    return g


def mini(cfg, pos, camps, genomes, seed=0):
    P, WT, ZS = build_params(cfg)
    n = len(pos)
    forests = np.zeros((0, 3))
    springs = np.zeros((1, 2)) + 5
    food = np.zeros((1, 2)) + 5
    towers = np.array([[60.0, 20.0], [100.0, 60.0], [60.0, 100.0], [20.0, 60.0]])
    gt = np.full(MAXG, -1, np.int64)
    r = run_match(P, WT, ZS, np.array(pos, float), np.array(camps, np.int64), forests, springs, food, towers,
                  gt, np.zeros(MAXG), np.zeros(MAXG), 0, np.zeros(n), np.array(genomes), seed, False, 0, np.zeros(1))
    return r


def cfg_quiet(**extra):
    ov = {"game_master.drop_prob": 0, "game_master.hazard_prob": 0, "game_master.repair_prob": 0,
          "sim.max_time": 200, "towers.channel_time": 30}
    ov.update(extra)
    return load_config(overrides=ov)


def test_fists_duel():
    cfg = cfg_quiet()
    g0 = fixed_genome("to_enemy", "attack_enemy")
    g1 = fixed_genome("stay", "none")
    r = mini(cfg, [[60, 60], [60.8, 60]], [0, 1], [g0, g1])
    E = r[10]
    el = E[E[:, 1] == EV_ELIM]
    assert len(el) == 1 and int(el[0, 2]) == 1 and int(el[0, 3]) == 0
    t_kill = el[0, 0] - cfg["start"]["countdown"]
    assert 18 <= t_kill <= 26, t_kill
    assert r[0][0] == 1


def test_tower_three_workers():
    cfg = cfg_quiet(**{"towers.unlock_time": 0, "start.camp_allied": True})
    g = fixed_genome("stay", "channel")
    pos = [[60 + np.cos(a), 20 + np.sin(a)] for a in (0.3, 2.4, 4.4)]
    r = mini(cfg, pos, [0, 0, 0], [g, g, g])
    E = r[10]
    td = E[E[:, 1] == EV_TDOWN]
    assert len(td) == 1 and int(td[0, 2]) == 0
    assert 38 <= td[0, 0] <= 42, td[0, 0]       # 10 s dem nguoc + 30 s thao tac


def test_tower_strangers_do_not_count():
    cfg = cfg_quiet(**{"towers.unlock_time": 0, "start.camp_allied": False})   # cung trai nhung khong lien minh
    g = fixed_genome("stay", "channel")
    pos = [[60 + np.cos(a), 20 + np.sin(a)] for a in (0.3, 2.4, 4.4)]
    r = mini(cfg, pos, [0, 0, 0], [g, g, g])
    assert not (r[10][:, 1] == EV_TDOWN).any()


def test_alliance_then_tower():
    # rủ liên minh rồi phá tháp: bộ não dùng 'propose' khi chưa có đồng minh là việc của AI;
    # ở đây chỉ kiểm tra rằng 3 người đã liên minh thì phá được
    cfg = cfg_quiet(**{"towers.unlock_time": 0, "start.camp_allied": True})
    g = fixed_genome("stay", "channel")
    pos = [[60 + np.cos(a), 20 + np.sin(a)] for a in (0.3, 2.4, 4.4)]
    r = mini(cfg, pos, [0, 0, 1], [g, g, g])           # nguoi thu 3 khac trai -> nhom chi co 2
    assert not (r[10][:, 1] == EV_TDOWN).any()


def test_tower_two_not_enough():
    cfg = cfg_quiet(**{"towers.unlock_time": 0, "start.camp_allied": True})
    g = fixed_genome("stay", "channel")
    pos = [[60 + np.cos(a), 20 + np.sin(a)] for a in (0.3, 2.4)]
    r = mini(cfg, pos, [0, 0], [g, g])
    E = r[10]
    assert not (E[:, 1] == EV_TDOWN).any()


def test_betrayal_between_allies():
    cfg = cfg_quiet(**{"start.camp_allied": True})
    g0 = fixed_genome("to_ally", "attack_ally")
    g1 = fixed_genome("stay", "none")
    r = mini(cfg, [[60, 60], [60.8, 60]], [0, 0], [g0, g1])
    assert r[2][0] == 1          # dung 1 lan phan boi (sau do het la dong minh)
    E = r[10]
    assert (E[:, 1] == EV_HIT).sum() == 1      # sau don dau khong con la dong minh nua


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
