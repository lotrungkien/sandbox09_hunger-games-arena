"""Diem tien hoa cua nguoi choi sau mot tran (dung chung cho phase 1 va phase 2)."""
import numpy as np


def player_scores(r, cfg):
    n = len(r["place"])
    place = r["place"]
    sc = (n - place) / (n - 1.0)
    if r["outcome"] == "escape":
        S = cfg.get("scoring", {})
        alive = place == 1
        sc[alive] = S.get("escape_score", 1.0)
        if S.get("contrib_rule", False):
            free = alive & (r["chan_time"] < S.get("contrib_min", 10))
            sc[free] = S.get("freerider_escape_score", 0.25)
    return sc
