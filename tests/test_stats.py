"""Kiem tra chi so chien dau va cac co che chinh cua engine.

Chay: python -m pytest -q tests   (hoac: python tests/test_stats.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arena.config import load_config  # noqa: E402
from arena.world import (A_ATTACK, A_CHANNEL, A_NONE, W_AXE, W_BOW, W_KNIFE,  # noqa: E402
                         W_NONE, W_SPEAR, World)


def duel_world(cfg=None):
    cfg = cfg or load_config(overrides={"game_master.drop_prob": 0, "game_master.hazard_prob": 0,
                                        "game_master.repair_prob": 0, "towers.unlock_time": 0, "start.camp_allied": False,
                                        "towers.channel_time": 30})
    w = World(cfg, seed=1)
    w.t = cfg["start"]["countdown"] + 0.01
    w.alive[:] = False
    w.alive[[0, 1]] = True
    w.ally[:] = False
    w.trust[:] = 0
    w.pos[0] = w.center
    w.pos[1] = w.center + np.array([0.8, 0])
    w.tgt[:] = w.pos
    w.facing[1] = np.array([-1.0, 0])      # B nhin ve phia A
    w.hunger[:] = 100
    w.thirst[:] = 100
    w.fatigue[:] = 0
    return w


def time_to_kill(weapon, armor=0, asleep=False, dist=0.8):
    w = duel_world()
    w.weapon[0] = weapon
    if weapon == W_BOW:
        w.arrows[0] = 99
    w.armor[1] = armor
    w.pos[1] = w.center + np.array([dist, 0])
    w.tgt[:] = w.pos
    if asleep:
        w.asleep[1] = True
        w.fatigue[1] = 60
    t0 = w.t
    while w.alive[1] and w.t - t0 < 120:
        w.act[0] = A_ATTACK
        w.act_tgt[0] = 1
        w.act[1] = A_NONE
        w.tgt[:] = w.pos
        w.step()
    return w.t - t0


def test_knife_ttk():
    t = time_to_kill(W_KNIFE)
    assert 3.0 <= t <= 5.0, t          # ~4 s nhu thiet ke


def test_fists_ttk():
    t = time_to_kill(W_NONE)
    assert 15.0 <= t <= 25.0, t


def test_armor_slows_kill():
    assert time_to_kill(W_KNIFE, armor=2) > time_to_kill(W_KNIFE, armor=0) * 1.4


def test_sleep_ambush_doubles():
    # nguoi ngu bi danh thuc ngay don dau, nen chi don dau duoc x2
    w = duel_world()
    w.weapon[0] = W_AXE
    w.asleep[1] = True
    w.fatigue[1] = 60          # con buon ngu, khong tu thuc
    w.act[0] = A_ATTACK
    w.act_tgt[0] = 1
    w.step()
    hit = [e for e in w.events if e.kind == "hit"][0]
    assert hit.info["dmg"] == 60 and "asleep" in hit.info["tags"]
    assert not w.asleep[1]


def test_bow_range():
    assert time_to_kill(W_BOW, dist=10) < 30
    w = duel_world()
    w.weapon[0] = W_BOW
    w.arrows[0] = 5
    w.pos[1] = w.center + np.array([20.0, 0])
    w.act[0] = A_ATTACK
    w.act_tgt[0] = 1
    for _ in range(30):
        w.step()
    assert not [e for e in w.events if e.kind == "hit"]


def test_betrayal_logged_and_witnessed():
    w = duel_world()
    w.alive[2] = True
    w.pos[2] = w.center + np.array([5.0, 0])
    w.ally[0, 1] = w.ally[1, 0] = True
    w.weapon[0] = W_SPEAR
    w.act[0] = A_ATTACK
    w.act_tgt[0] = 1
    w.step()
    ev = [e for e in w.events if e.kind == "betrayal"]
    assert ev and ev[0].info["witnesses"] == [2]
    assert not w.ally[0, 1] and w.trust[2, 0] < 0


def test_tower_needs_three():
    w = duel_world()
    k = 0
    tp = w.tower_pos[k]
    for n_workers, expect_down in ((2, False), (3, True)):
        w2 = duel_world()
        w2.alive[:n_workers] = True
        w2.ally[:n_workers, :n_workers] = True
        np.fill_diagonal(w2.ally, False)
        for i in range(n_workers):
            w2.pos[i] = tp + np.array([1.0 * np.cos(i * 2.1), 1.0 * np.sin(i * 2.1)])
        w2.tgt[:] = w2.pos
        for _ in range(int(35 / w2.dt)):
            w2.act[:n_workers] = A_CHANNEL
            w2.act_tgt[:n_workers] = k
            w2.step()
        assert (not w2.tower_up[k]) == expect_down


def test_tower_strangers_do_not_count():
    w = duel_world()
    w.alive[:3] = True
    for i in range(3):
        w.pos[i] = w.tower_pos[0] + np.array([np.cos(i * 2.1), np.sin(i * 2.1)])
    w.tgt[:] = w.pos
    for _ in range(int(35 / w.dt)):
        w.act[:3] = A_CHANNEL
        w.act_tgt[:3] = 0
        w.step()
    assert w.tower_up[0]


def test_escape_when_all_towers_down():
    w = duel_world()
    w.tower_up[:] = False
    w.tower_up[0] = True
    w.alive[:3] = True
    w.ally[:3, :3] = True
    np.fill_diagonal(w.ally, False)
    for i in range(3):
        w.pos[i] = w.tower_pos[0] + np.array([np.cos(i * 2.1), np.sin(i * 2.1)])
    w.tgt[:] = w.pos
    for _ in range(int(35 / w.dt)):
        w.act[:3] = A_CHANNEL
        w.act_tgt[:3] = 0
        w.step()
        if w.over:
            break
    assert w.over and w.outcome == "escape" and (w.place[:3] == 1).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
    print("knife", round(time_to_kill(W_KNIFE), 1), "s | spear", round(time_to_kill(W_SPEAR), 1),
          "s | axe", round(time_to_kill(W_AXE), 1), "s | fists", round(time_to_kill(W_NONE), 1), "s")
