"""Bot luat cung de kiem tra luat choi truoc khi cho AI hoc.

5 kieu: rusher (lao vao kho), hider (tron), loyal (trung thanh),
betrayer (phan boi), rebel (noi day). Bot khong hoc gi ca; chung chi
dung de xem co che chay dung va can bang.
"""
import math

import numpy as np

from .world import (A_ATTACK, A_CHANNEL, A_NONE, A_PICKUP, A_PROPOSE, A_SLEEP,
                    W_AXE, W_BOW, W_KNIFE, W_NONE, W_SPEAR)

ROLES = ["rusher", "hider", "loyal", "betrayer", "rebel"]
WEAPON_RANK = {W_NONE: 0, W_BOW: 1, W_KNIFE: 2, W_SPEAR: 3, W_AXE: 4}


def assign_roles(cfg, rng, n):
    mix = cfg["bots"]
    pool = []
    for r in ROLES:
        pool += [r] * mix.get(r, 0)
    while len(pool) < n:
        pool.append(ROLES[len(pool) % len(ROLES)])
    pool = pool[:n]
    rng.shuffle(pool)
    return pool


class BotPolicy:
    def __init__(self, world):
        self.w = world
        self.mem = [dict() for _ in range(world.n)]
        world.accept_fn = self.accept

    # ------------------------------------------------ tien ich
    def accept(self, j, i):
        w = self.w
        role = w.roles[j]
        t = w.trust[j, i]
        n_allies = int(w.ally[j].sum())
        if role == "rusher":
            return t >= 0.3
        if role == "hider":
            return t >= 0.5
        if role == "rebel":
            return t >= -0.1
        if role == "betrayer":
            return t >= -0.2
        return t >= 0.05 and n_allies < 4          # loyal

    def visible_enemies(self, i):
        w = self.w
        res = []
        for j in np.where(w.alive)[0]:
            if j == i or w.ally[i, j]:
                continue
            if w.can_see(i, j):
                res.append((w.dist(i, j), int(j)))
        res.sort()
        return res

    def nearest_water(self, p):
        w = self.w
        v = p - w.lake[:2]
        dl = max(np.hypot(*v), 1e-6)
        lake_pt = w.lake[:2] + v / dl * (w.lake[2] + 0.8)
        cands = [lake_pt] + [s for s in w.springs]
        d = [np.hypot(*(c - p)) for c in cands]
        k = int(np.argmin(d))
        return cands[k], d[k]

    def nearest_food(self, p):
        w = self.w
        ok = w.food_amt > 0
        if not ok.any():
            return None, 1e9
        idx = np.where(ok)[0]
        d = np.hypot(*(w.food_pos[idx] - p).T)
        k = int(np.argmin(d))
        return w.food_pos[idx[k]], d[k]

    def in_zone_point(self, p, margin=4.0):
        w = self.w
        v = p - w.zone_c
        d = np.hypot(*v)
        lim = max(1.0, w.zone_to_r - margin) if w.zone_step else w.zone_r - margin
        if d <= lim:
            return p
        return w.zone_c + v / max(d, 1e-6) * lim

    def want_item(self, i, typ):
        w = self.w
        role = w.roles[i]
        if typ == "crate":
            return 3.0
        if typ in ("knife", "spear", "axe", "bow"):
            rank = {"bow": 1, "knife": 2, "spear": 3, "axe": 4}[typ]
            if role == "hider" and typ == "axe":
                rank = 1.5
            cur = WEAPON_RANK[w.weapon[i]]
            return 2.0 + rank - cur if rank > cur else 0.0
        if typ in ("light_armor", "heavy_armor"):
            if role == "hider" and typ == "heavy_armor":
                return 0.0
            cur = w.armor[i]
            new = 1 if typ == "light_armor" else 2
            return 2.5 if new > cur else 0.0
        if typ == "shield":
            return 1.5 if not w.shield[i] else 0.0
        if typ == "backpack":
            return 2.5 if w.food_stock[i] + w.water_stock[i] < 3 else 0.5
        if typ == "medkit":
            return 1.5 if w.medkits[i] < 2 else 0.0
        if typ == "toolkit":
            if w.toolkit[i]:
                return 0.0
            return 3.5 if role in ("rebel", "loyal") else 0.8
        return 0.0

    def best_item(self, i, max_d=12.0, ring=None):
        w = self.w
        best, bk = 0.0, -1
        for k, it in enumerate(w.ground):
            if it is None:
                continue
            d = math.hypot(it["x"] - w.pos[i][0], it["y"] - w.pos[i][1])
            if d > max_d:
                continue
            if ring is not None and it.get("depot"):
                rc = math.hypot(it["x"] - w.center[0], it["y"] - w.center[1])
                if ring == "outer" and rc < 5:
                    continue
            score = self.want_item(i, it["type"]) / (1.0 + d / 6.0)
            if score > best:
                best, bk = score, k
        return bk

    def set_move(self, i, p, run=False):
        w = self.w
        w.tgt[i] = p
        w.run[i] = run

    # ------------------------------------------------ chinh sach
    def __call__(self, w):
        since_gong = w.t - w.cfg["start"]["countdown"]
        for i in np.where(w.alive)[0]:
            if w.asleep[i]:
                continue
            w.act[i] = A_NONE
            w.act_tgt[i] = -1
            w.throw[i] = False
            if since_gong < 0:
                continue
            if since_gong < 25 and self.opening(i, since_gong):
                continue
            self.decide(i)

    def opening(self, i, since):
        w = self.w
        m = self.mem[i]
        role = w.roles[i]
        if "plan" not in m:
            r = w.rng.random()
            if role == "rusher":
                m["plan"] = "inner"
            elif role == "hider":
                m["plan"] = "flee" if r < 0.85 else "outer"
            elif role == "rebel":
                m["plan"] = "inner" if r < 0.35 else ("outer" if r < 0.8 else "flee")
            else:
                m["plan"] = "outer" if r < 0.6 else ("inner" if r < 0.75 else "flee")
            if m["plan"] in ("inner", "outer"):
                w.rushed[i] = True
        if m["plan"] == "flee":
            fp = self.flee_forest(i)
            self.set_move(i, fp, run=True)
            return True
        # da co vu khi (rusher: them giap) thi roi kho
        enough = w.weapon[i] != 0 and (role != "rusher" or w.armor[i] > 0 or since > 15)
        if enough and m["plan"] != "flee":
            m["plan"] = "flee"
        # tranh do trong kho; neu bi danh thi danh tra
        en = self.visible_enemies(i)
        if en and en[0][0] < 2.5 and (w.weapon[i] or role == "rusher"):
            w.act[i] = A_ATTACK
            w.act_tgt[i] = en[0][1]
            self.set_move(i, w.pos[en[0][1]], run=True)
            return True
        k = self.best_item(i, max_d=40, ring=m["plan"] if m["plan"] == "outer" else None)
        if k >= 0:
            it = w.ground[k]
            self.set_move(i, np.array([it["x"], it["y"]]), run=True)
            w.act[i] = A_PICKUP
            w.act_tgt[i] = k
            return True
        if role != "rusher":
            m["plan"] = "flee"
        return False

    def flee_forest(self, i):
        w = self.w
        m = self.mem[i]
        if "forest" not in m:
            away = w.pos[i] - w.center
            best, bf = -1e9, None
            for f in w.forests:
                v = f[:2] - w.pos[i]
                score = -np.hypot(*v) + 0.5 * np.dot(v, away) / max(np.hypot(*away), 1e-6)
                if score > best:
                    best, bf = score, f
            m["forest"] = bf[:2].copy() if bf is not None else w.pos[i] + away * 0.5
        return self.in_zone_point(m["forest"])

    def decide(self, i):
        w = self.w
        role = w.roles[i]
        m = self.mem[i]
        pos = w.pos[i]
        en = self.visible_enemies(i)
        threat = en[0] if en else None
        allies = [int(j) for j in np.where(w.ally[i] & w.alive)[0]]

        # 1) hiem hoa: chay ra
        for h in w.hazards:
            v = pos - np.array(h[:2])
            d = np.hypot(*v)
            if d < h[2] + 1.5:
                self.set_move(i, self.in_zone_point(pos + v / max(d, 1e-6) * (h[2] + 4)), run=True)
                return

        # 2) phan boi (betrayer)
        if role == "betrayer" and allies and self.betray_check(i, allies):
            return

        # 3) bi danh hoac ke thu qua gan: danh tra / bo chay
        recently_hit = w.t - w.last_hit_t[i] < 3
        if threat:
            d, j = threat
            armed = w.weapon[i] != W_NONE
            if w.hp[i] < 30 and role != "rusher":
                v = pos - w.pos[j]
                self.set_move(i, self.in_zone_point(pos + v / max(d, 1e-6) * 12), run=True)
                return
            aggressive = role in ("rusher", "betrayer") and armed and d < 14 and self.advantage(i, j)
            if role == "rusher" and w.hp[i] < 50 and not recently_hit:
                aggressive = False
            if aggressive or (recently_hit and d < 4) or (armed and d < 2.5):
                self.engage(i, j, d)
                return
            if role == "hider" and d < 12:
                v = pos - w.pos[j]
                self.set_move(i, self.in_zone_point(pos + v / max(d, 1e-6) * 10), run=d < 6)
                return

        # 4) ngoai vung an toan
        zd = np.hypot(*(pos - w.zone_c))
        if zd > w.zone_r - 2 or (w.zone_step and np.hypot(*(pos - w.zone_to_c)) > w.zone_to_r - 2):
            self.set_move(i, self.in_zone_point(pos, margin=5), run=zd > w.zone_r)
            return

        # 5) nhu cau
        if w.thirst[i] < 45 and w.water_stock[i] == 0:
            p, d = self.nearest_water(pos)
            self.set_move(i, p, run=w.thirst[i] < 15)
            return
        if w.hunger[i] < 45 and w.food_stock[i] == 0:
            p, d = self.nearest_food(pos)
            if p is not None:
                self.set_move(i, p)
                return

        # 6) ngu
        if self.sleep_check(i, allies):
            return

        # 7) nhat do gan
        k = self.best_item(i, max_d=10 if role != "rusher" else 20)
        if k >= 0:
            it = w.ground[k]
            self.set_move(i, np.array([it["x"], it["y"]]))
            w.act[i] = A_PICKUP
            w.act_tgt[i] = k
            return

        # 8) thap
        if self.tower_check(i, allies):
            return

        # 9) lien minh
        if self.alliance_check(i, allies):
            return

        # 10) san moi (rusher) / di cung dong minh / lang thang
        if role == "rusher" and threat and w.weapon[i] and self.advantage(i, threat[1]) and w.hp[i] >= 50:
            self.engage(i, threat[1], threat[0])
            return
        if allies and role in ("loyal", "betrayer", "rebel"):
            c = w.pos[allies].mean(0)
            if np.hypot(*(c - pos)) > 6:
                self.set_move(i, self.in_zone_point(c))
                return
        if role == "hider":
            self.set_move(i, self.flee_forest(i))
            return
        if "wander" not in m or np.hypot(*(m["wander"] - pos)) < 2 or w.rng.random() < 0.02:
            ang = w.rng.uniform(0, 2 * math.pi)
            r = w.rng.uniform(0, w.zone_r * 0.7)
            m["wander"] = w.zone_c + r * np.array([math.cos(ang), math.sin(ang)])
        self.set_move(i, self.in_zone_point(m["wander"]))

    def advantage(self, i, j):
        w = self.w
        mine = WEAPON_RANK[w.weapon[i]] + w.armor[i]
        theirs = WEAPON_RANK[w.weapon[j]] + w.armor[j]
        return mine >= theirs and w.hp[i] >= 0.8 * w.hp[j]

    def engage(self, i, j, d):
        w = self.w
        w.act[i] = A_ATTACK
        w.act_tgt[i] = j
        wpn = w.weapon[i]
        if wpn == W_BOW and 4 <= d <= 14 and w.arrows[i] > 0:
            self.set_move(i, w.pos[i])            # dung yen ban
        elif wpn == W_SPEAR and 3 < d <= 8 and w.rng.random() < 0.3:
            w.throw[i] = True
            self.set_move(i, w.pos[i])
        else:
            self.set_move(i, w.pos[j], run=True)

    def betray_check(self, i, allies):
        w = self.w
        alive = w.alive_count()
        for j in allies:
            d = w.dist(i, j)
            if d > 10:
                continue
            others_awake = [k for k in allies if k != j and not w.asleep[k] and w.dist(k, j) < 6]
            if w.asleep[j] and not others_awake and w.weapon[i]:
                self.engage(i, j, d)
                return True
            if w.channel[j] >= 0 and alive <= 16 and w.weapon[i]:
                self.engage(i, j, d)
                return True
            if alive <= 6 and w.weapon[i] and w.hp[j] < w.hp[i]:
                self.engage(i, j, d)
                return True
        return False

    def sleep_check(self, i, allies):
        w = self.w
        role = w.roles[i]
        f = w.fatigue[i]
        if f < 55:
            return False
        if not w.is_night() and f < 85:
            return False
        sleeping_ally_near = any(w.asleep[j] and w.dist(i, j) < 6 for j in allies)
        if role == "loyal" and sleeping_ally_near and f < 92:
            # gac cho dong minh
            jj = [j for j in allies if w.asleep[j]][0]
            self.set_move(i, w.pos[jj] + np.array([1.2, 0.0]))
            return True
        if role == "hider" and not w.in_forest(w.pos[i]):
            self.set_move(i, self.flee_forest(i))
            return True
        w.act[i] = A_SLEEP
        return True

    def tower_check(self, i, allies):
        w = self.w
        role = w.roles[i]
        up = np.where(w.tower_up)[0]
        if not len(up) or w.t < w.cfg["towers"]["unlock_time"] - 30:
            return False
        pos = w.pos[i]
        d = np.hypot(*(w.tower_pos[up] - pos).T)
        # chi xet thap trong vung an toan
        zd = np.hypot(*(w.tower_pos[up] - w.zone_c).T)
        ok = zd < w.zone_r - 1
        if not ok.any():
            return False
        focal = np.where(ok, zd, 1e9)
        k = int(up[int(np.argmin(focal))])
        dk = float(np.hypot(*(w.tower_pos[k] - pos)))
        workers = np.where(w.alive & (w.channel == k))[0]
        trusted = all(w.trust[i, j] >= -0.1 for j in workers if j != i)
        join = False
        if role == "rebel":
            join = True
        elif role in ("loyal", "betrayer"):
            ally_working = any(w.channel[j] >= 0 for j in allies)
            join = ally_working or (len(workers) >= 1 and dk < 25 and trusted) or \
                (len(allies) >= 2 and w.rng.random() < 0.05)
            if ally_working:
                kk = [w.channel[j] for j in allies if w.channel[j] >= 0][0]
                k, dk = int(kk), float(np.hypot(*(w.tower_pos[kk] - pos)))
        elif role == "hider":
            join = len(workers) >= 2 and dk < 12 and trusted
        elif role == "rusher":
            join = len(workers) >= 2 and dk < 8 and trusted and w.rng.random() < 0.3
        if not join:
            return False
        if dk <= w.cfg["towers"]["work_radius"] - 0.2:
            w.act[i] = A_CHANNEL
            w.act_tgt[i] = k
            self.set_move(i, pos)
            if role in ("rebel", "loyal"):
                self.recruit(i)
            return True
        ang = (i * 2.4) % (2 * math.pi)
        spot = w.tower_pos[k] + 1.4 * np.array([math.cos(ang), math.sin(ang)])
        self.set_move(i, spot, run=dk < 15)
        return True

    def recruit(self, i):
        # dang thao tac thi khong rui ru duoc; chi ru khi dung cho o thap
        w = self.w
        if w.channel[i] >= 0:
            return
        asked = self.mem[i].setdefault("asked", {})
        for d, j in self.visible_enemies(i):
            if d < 8 and w.trust[i, j] >= -0.1 and w.t - asked.get(j, -1e9) > 90:
                asked[j] = w.t
                w.act[i] = A_PROPOSE
                w.act_tgt[i] = j
                return

    def alliance_check(self, i, allies):
        w = self.w
        role = w.roles[i]
        if role in ("rusher", "hider"):
            return False
        cap = {"loyal": 4, "rebel": 6, "betrayer": 5}[role]
        if len(allies) >= cap:
            return False
        asked = self.mem[i].setdefault("asked", {})
        for d, j in self.visible_enemies(i):
            if d < 8 and w.trust[i, j] >= -0.1 and w.t - asked.get(j, -1e9) > 90 and w.rng.random() < 0.3:
                asked[j] = w.t
                w.act[i] = A_PROPOSE
                w.act_tgt[i] = j
                self.set_move(i, w.pos[j])
                return True
        return False
