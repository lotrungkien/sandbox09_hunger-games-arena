"""Engine dau truong Sandbox 09.

Mot tran = 48 nguoi choi, 1 quan tro. Engine chi lo luat choi va ghi log;
ai ra quyet dinh (bot luat cung, mang no-ron, quan tro) nam o module khac va
dien vao mang `intent` moi decision_interval giay.
"""
import math

import numpy as np

# ---------- ma so ----------
WEAPONS = ["none", "knife", "spear", "axe", "bow"]
W_NONE, W_KNIFE, W_SPEAR, W_AXE, W_BOW = range(5)
ARMORS = ["none", "light_armor", "heavy_armor"]

ITEM_TYPES = ["knife", "spear", "axe", "bow", "light_armor", "heavy_armor",
              "shield", "backpack", "medkit", "toolkit", "crate"]

A_NONE, A_ATTACK, A_PICKUP, A_SLEEP, A_CHANNEL, A_PROPOSE, A_LEAVE = range(7)


class Event:
    __slots__ = ("t", "kind", "a", "b", "info")

    def __init__(self, t, kind, a=-1, b=-1, info=None):
        self.t, self.kind, self.a, self.b, self.info = t, kind, a, b, info or {}

    def as_dict(self):
        return {"t": round(self.t, 1), "kind": self.kind, "a": int(self.a), "b": int(self.b), **self.info}


class World:
    def __init__(self, cfg, seed=0, roles=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.t = 0.0
        self.dt = cfg["sim"]["dt"]
        self.events = []
        self.over = False
        self.outcome = None          # "last_standing" | "escape" | "timeout"
        self._build_map()
        self._spawn_players(roles)
        self._spawn_depot()
        self._init_zone()
        self._init_towers()
        self.hazards = []            # [x, y, r, t_end]
        self.gm_next = cfg["game_master"]["interval"]
        self.next_decision = 0.0

    # ======================================================= khoi tao
    def _build_map(self):
        c = self.cfg["map"]
        self.size = c["size"]
        self.center = np.array([self.size / 2, self.size / 2])
        self.dome_r = c["dome_radius"]
        self.lake = np.array([c["lake"]["x"], c["lake"]["y"], c["lake"]["r"]], dtype=float)
        # suoi: rai trong vong 15-50 m quanh tam, tranh ho
        self.springs = self._scatter(c["springs"], 15, 50, avoid_lake=4)
        # rung
        fr = []
        for p in self._scatter(c["forest_patches"], 30, 52, avoid_lake=6):
            fr.append([p[0], p[1], self.rng.uniform(*c["forest_radius"])])
        self.forests = np.array(fr)
        self.food_pos = self._scatter(c["food_nodes"], 12, 54, avoid_lake=3)
        self.food_amt = np.full(len(self.food_pos), c["food_per_node"], dtype=int)
        self.food_timer = np.zeros(len(self.food_pos))
        self.ground = []             # vat pham tren mat dat: dict(type, x, y, extra)

    def _scatter(self, n, rmin, rmax, avoid_lake=0.0):
        pts = []
        while len(pts) < n:
            ang = self.rng.uniform(0, 2 * math.pi)
            r = math.sqrt(self.rng.uniform(rmin ** 2, rmax ** 2))
            p = self.center + r * np.array([math.cos(ang), math.sin(ang)])
            if np.hypot(*(p - self.lake[:2])) < self.lake[2] + avoid_lake:
                continue
            pts.append(p)
        return np.array(pts)

    def _spawn_players(self, roles):
        s = self.cfg["start"]
        n = s["players"]
        self.n = n
        ang = np.arange(n) / n * 2 * math.pi + self.rng.uniform(0, 2 * math.pi)
        self.pos = self.center + s["pedestal_radius"] * np.stack([np.cos(ang), np.sin(ang)], 1)
        self.pedestals = self.pos.copy()
        self.facing = -(self.pos - self.center) / s["pedestal_radius"]
        # trai: 4 nguoi lien ke nhau tren vong buc
        per = n // s["camps"]
        self.camp = np.arange(n) // per
        p = self.cfg["player"]
        self.hp = np.full(n, float(p["hp"]))
        self.alive = np.ones(n, bool)
        self.stamina = np.full(n, float(p["stamina"]))
        self.hunger = np.full(n, 100.0)
        self.thirst = np.full(n, 100.0)
        self.fatigue = self.rng.uniform(0, 30, n)
        self.asleep = np.zeros(n, bool)
        self.weapon = np.zeros(n, int)
        self.arrows = np.zeros(n, int)
        self.armor = np.zeros(n, int)
        self.shield = np.zeros(n, bool)
        self.food_stock = np.zeros(n, int)
        self.water_stock = np.zeros(n, int)
        self.medkits = np.zeros(n, int)
        self.toolkit = np.zeros(n, bool)
        self.cooldown = np.zeros(n)
        self.busy = np.zeros(n)              # dang nhat do / dung bang
        self.busy_item = np.full(n, -1)
        self.heal_left = np.zeros(n)
        self.channel = np.full(n, -1)
        self.last_hit_t = np.full(n, -99.0)
        self.elim_t = np.full(n, np.inf)
        self.elim_by = np.full(n, -1)
        self.place = np.zeros(n, int)        # thu hang cuoi
        self.kills = np.zeros(n, int)
        self.betrayals = np.zeros(n, int)
        self.ally = np.zeros((n, n), bool)
        self.trust = np.zeros((n, n))
        same = self.camp[:, None] == self.camp[None, :]
        self.trust[same] = s["camp_trust"]
        np.fill_diagonal(self.trust, 1.0)
        self.ally[same] = bool(s.get("camp_allied", True))
        np.fill_diagonal(self.ally, False)
        self.roles = roles if roles is not None else ["?"] * n
        # y dinh do AI dien
        self.tgt = self.pos.copy()
        self.run = np.zeros(n, bool)
        self.act = np.zeros(n, int)
        self.act_tgt = np.full(n, -1)
        self.throw = np.zeros(n, bool)
        # thong ke man mo dau
        self.rushed = np.zeros(n, bool)
        self.start_item = np.full(n, -1)

    def _spawn_depot(self):
        d = self.cfg["depot"]
        specs = []
        for name, w in self.cfg["weapons"].items():
            specs += [(name, w["ring"])] * w["count"]
        for name, it in self.cfg["items"].items():
            specs += [(name, it["ring"])] * it["count"]
        for name, ring in specs:
            lo, hi = d["inner_ring"] if ring == "inner" else d["outer_ring"]
            ang = self.rng.uniform(0, 2 * math.pi)
            r = math.sqrt(self.rng.uniform(lo ** 2, hi ** 2))
            p = self.center + r * np.array([math.cos(ang), math.sin(ang)])
            self.ground.append({"type": name, "x": p[0], "y": p[1], "depot": True})

    def _init_zone(self):
        self.zone_c = self.center.copy()
        self.zone_from_c = self.center.copy()
        self.zone_to_c = self.center.copy()
        self.zone_r = float(self.cfg["zone"]["schedule"][0][1])
        self.zone_from_r = self.zone_r
        self.zone_to_r = self.zone_r
        self.zone_step = 0
        self.zone_t0 = 0.0

    def _init_towers(self):
        c = self.cfg["towers"]
        a0 = self.rng.uniform(0, 2 * math.pi)
        ang = a0 + np.arange(c["count"]) * 2 * math.pi / c["count"]
        self.tower_pos = self.center + c["radius"] * np.stack([np.cos(ang), np.sin(ang)], 1)
        # ho nam ngay tren vong thap: neu mot thap roi vao (hoac sat) ho thi khong ai thao tac duoc,
        # tran do khong the thoat. Xoay ca vong thap nua khoang cach giua hai thap.
        if c.get("avoid_lake", True):
            d = np.hypot(*(self.tower_pos - self.lake[:2]).T)
            if (d < self.lake[2] + c["work_radius"] + 2.0).any():
                ang = ang + math.pi / c["count"]
                self.tower_pos = self.center + c["radius"] * np.stack([np.cos(ang), np.sin(ang)], 1)
        self.tower_up = np.ones(c["count"], bool)
        self.tower_prog = np.zeros(c["count"])
        self.tower_repair_ready = np.zeros(c["count"])

    # ======================================================= tien ich
    def log(self, kind, a=-1, b=-1, **info):
        self.events.append(Event(self.t, kind, a, b, info))

    def is_night(self):
        s = self.cfg["sim"]
        return (self.t % s["day_length"]) >= s["day_length"] - s["night_length"]

    def day(self):
        return int(self.t // self.cfg["sim"]["day_length"]) + 1

    def in_forest(self, p):
        if len(self.forests) == 0:
            return False
        d = np.hypot(self.forests[:, 0] - p[0], self.forests[:, 1] - p[1])
        return bool((d < self.forests[:, 2]).any())

    def can_see(self, i, j):
        d = np.hypot(*(self.pos[j] - self.pos[i]))
        pl = self.cfg["player"]
        rng = pl["forest_view_range"] if self.in_forest(self.pos[j]) else pl["view_range"]
        if self.is_night():
            rng *= 0.6
        return d <= rng

    def dist(self, i, j):
        return float(np.hypot(*(self.pos[j] - self.pos[i])))

    def alive_count(self):
        return int(self.alive.sum())

    def weapon_stats(self, i):
        w = self.weapon[i]
        if w == W_NONE:
            return self.cfg["player"]["fists"]
        return self.cfg["weapons"][WEAPONS[w]]

    def near_water(self, p, r=2.0):
        if np.hypot(*(p - self.lake[:2])) < self.lake[2] + r:
            return True
        return bool((np.hypot(*(self.springs - p).T) < r).any())

    # ======================================================= mot nhip
    def step(self):
        if self.over:
            return
        cd = self.cfg["start"]["countdown"]
        if self.t < cd:
            self.t += self.dt
            if self.t >= cd:
                self.log("gong")
            return
        self._move()
        self._needs()
        self._zone_and_hazards()
        self._actions()
        self._towers()
        self._game_master()
        self._check_end()
        self.t += self.dt

    # ---------- di chuyen
    def _move(self):
        p = self.cfg["player"]
        dt = self.dt
        a = self.alive & ~self.asleep & (self.busy <= 0) & (self.channel < 0)
        vec = self.tgt - self.pos
        d = np.hypot(vec[:, 0], vec[:, 1])
        moving = a & (d > 0.3)
        slow = np.zeros(self.n)
        for wi in (W_AXE,):
            slow[self.weapon == wi] += self.cfg["weapons"]["axe"]["slow"]
        heavy = self.armor == 2
        slow[heavy] += self.cfg["items"]["heavy_armor"]["slow"]
        run = moving & self.run & (self.stamina > 5)
        speed = np.where(run, p["run_speed"], p["walk_speed"]) * (1 - slow)
        cost = p["stamina_run_cost"] * np.where(heavy, self.cfg["items"]["heavy_armor"]["stamina_mult"], 1.0)
        self.stamina = np.where(run, self.stamina - cost * dt,
                                np.minimum(p["stamina"], self.stamina + p["stamina_regen"] * dt))
        step = np.minimum(speed * dt, d)
        dirn = np.zeros_like(vec)
        dirn[moving] = vec[moving] / d[moving, None]
        self.pos[moving] += dirn[moving] * step[moving, None]
        self.facing[moving] = dirn[moving]
        # tach nguoi chong len nhau
        al = np.where(self.alive)[0]
        if len(al) > 1:
            P = self.pos[al]
            diff = P[:, None, :] - P[None, :, :]
            dd = np.hypot(diff[..., 0], diff[..., 1]) + np.eye(len(al))
            push = np.clip(0.7 - dd, 0, None)
            np.fill_diagonal(push, 0)
            if push.any():
                f = (diff / dd[..., None] * push[..., None]).sum(1) * 0.5
                self.pos[al] += f
        # ho, thap, mai vom
        v = self.pos - self.lake[:2]
        dl = np.hypot(v[:, 0], v[:, 1])
        inside = dl < self.lake[2]
        if inside.any():
            self.pos[inside] = self.lake[:2] + v[inside] / dl[inside, None] * self.lake[2]
        for tp in self.tower_pos:
            v = self.pos - tp
            dl = np.hypot(v[:, 0], v[:, 1])
            inside = dl < 1.0
            if inside.any():
                self.pos[inside] = tp + v[inside] / np.maximum(dl[inside, None], 1e-6) * 1.0
        v = self.pos - self.center
        dl = np.hypot(v[:, 0], v[:, 1])
        out = dl > self.dome_r - 0.5
        if out.any():
            self.pos[out] = self.center + v[out] / dl[out, None] * (self.dome_r - 0.5)

    # ---------- nhu cau
    def _needs(self):
        p = self.cfg["player"]
        dt = self.dt
        al = self.alive
        self.hunger[al] = np.maximum(0, self.hunger[al] - p["hunger_decay"] * dt)
        self.thirst[al] = np.maximum(0, self.thirst[al] - p["thirst_decay"] * dt)
        # an/uong tu balo
        for i in np.where(al & (self.hunger < 35) & (self.food_stock > 0))[0]:
            self.food_stock[i] -= 1
            self.hunger[i] = min(100, self.hunger[i] + p["eat_amount"])
        for i in np.where(al & (self.thirst < 35) & (self.water_stock > 0))[0]:
            self.water_stock[i] -= 1
            self.thirst[i] = min(100, self.thirst[i] + p["drink_amount"])
        # hai qua, uong nuoc khi dung gan
        awake = al & ~self.asleep
        if len(self.food_pos):
            for i in np.where(awake & (self.hunger < 80))[0]:
                d = np.hypot(*(self.food_pos - self.pos[i]).T)
                k = int(np.argmin(d))
                if d[k] < 1.5 and self.food_amt[k] > 0:
                    self.food_amt[k] -= 1
                    self.hunger[i] = min(100, self.hunger[i] + p["eat_amount"])
        for i in np.where(awake & (self.thirst < 80))[0]:
            if self.near_water(self.pos[i]):
                self.thirst[i] = min(100, self.thirst[i] + p["drink_amount"] * dt / 2.0)
        # thuc an moc lai
        empty = self.food_amt < self.cfg["map"]["food_per_node"]
        self.food_timer[empty] += dt
        grow = self.food_timer >= self.cfg["map"]["food_regrow"]
        self.food_amt[grow] += 1
        self.food_timer[grow] = 0
        # doi khat gay sat thuong, no du hoi mau
        starving = al & ((self.hunger <= 0) | (self.thirst <= 0))
        self._damage_env(starving, p["starving_damage"] * dt, "starvation")
        fed = al & (self.hunger > 50) & (self.thirst > 50)
        self.hp[fed] = np.minimum(p["hp"], self.hp[fed] + p["regen"] * dt)
        # bang cuu thuong
        h = al & (self.heal_left > 0)
        if h.any():
            rate = self.cfg["items"]["medkit"]["heal"] / self.cfg["items"]["medkit"]["duration"]
            amt = np.minimum(self.heal_left[h], rate * dt)
            self.hp[h] = np.minimum(p["hp"], self.hp[h] + amt)
            self.heal_left[h] -= amt
        # tu dung bang khi it mau va 4 s khong bi danh
        for i in np.where(al & (self.medkits > 0) & (self.hp < 45) & (self.heal_left <= 0)
                          & (self.t - self.last_hit_t > 4))[0]:
            self.medkits[i] -= 1
            self.heal_left[i] = self.cfg["items"]["medkit"]["heal"]
            self.busy[i] = max(self.busy[i], self.cfg["items"]["medkit"]["duration"])
            self.log("medkit", i)
        # met moi, ngu
        self.fatigue[al & ~self.asleep] += p["fatigue_rate"] * dt
        sl = al & self.asleep
        self.fatigue[sl] = np.maximum(0, self.fatigue[sl] - p["sleep_recovery"] * dt)
        wake = sl & (self.fatigue <= 2)
        self.asleep[wake] = False
        forced = al & ~self.asleep & (self.fatigue >= 100)
        for i in np.where(forced)[0]:
            self._fall_asleep(i)
        self.busy = np.maximum(0, self.busy - dt)

    def _fall_asleep(self, i):
        if not self.asleep[i]:
            self.asleep[i] = True
            self.channel[i] = -1
            self.log("sleep", i)

    # ---------- vung an toan va hiem hoa
    def _zone_and_hazards(self):
        z = self.cfg["zone"]
        sch = z["schedule"]
        if self.zone_step + 1 < len(sch) and self.t >= sch[self.zone_step + 1][0]:
            self.zone_step += 1
            self.zone_from_c, self.zone_from_r = self.zone_c.copy(), self.zone_r
            new_r = float(sch[self.zone_step][1])
            # tam moi: quan tro ngau nhien chon diem sao cho vong moi nam trong vong cu
            off = max(0.0, self.zone_r - new_r)
            ang = self.rng.uniform(0, 2 * math.pi)
            rr = self.rng.uniform(0, off * 0.6)
            self.zone_to_c = self.zone_c + rr * np.array([math.cos(ang), math.sin(ang)])
            self.zone_to_r = new_r
            self.zone_t0 = self.t
            self.log("zone_shrink", r=new_r)
        if self.zone_step > 0:
            k = min(1.0, (self.t - self.zone_t0) / z["shrink_time"])
            self.zone_c = self.zone_from_c + (self.zone_to_c - self.zone_from_c) * k
            self.zone_r = self.zone_from_r + (self.zone_to_r - self.zone_from_r) * k
        d = np.hypot(*(self.pos - self.zone_c).T)
        outside = self.alive & (d > self.zone_r)
        self._damage_env(outside, z["outside_damage"] * self.dt, "zone")
        g = self.cfg["game_master"]
        self.hazards = [h for h in self.hazards if h[3] > self.t]
        for h in self.hazards:
            d = np.hypot(self.pos[:, 0] - h[0], self.pos[:, 1] - h[1])
            self._damage_env(self.alive & (d < h[2]), g["hazard_damage"] * self.dt, "hazard")

    def _damage_env(self, mask, amount, cause):
        if not mask.any():
            return
        self.hp[mask] -= amount
        for i in np.where(mask & (self.hp <= 0))[0]:
            self._eliminate(i, -1, cause)

    # ---------- hanh dong
    def _actions(self):
        dt = self.dt
        self.cooldown = np.maximum(0, self.cooldown - dt)
        for i in np.where(self.alive)[0]:
            if not self.alive[i] or self.asleep[i]:
                continue
            a = self.act[i]
            if a == A_ATTACK:
                self.channel[i] = -1
                self._try_attack(i, self.act_tgt[i])
            elif a == A_PICKUP:
                self.channel[i] = -1
                self._try_pickup(i, self.act_tgt[i])
            elif a == A_SLEEP:
                self.act[i] = A_NONE
                self._fall_asleep(i)
            elif a == A_CHANNEL:
                k = self.act_tgt[i]
                if 0 <= k < len(self.tower_up) and self.tower_up[k] and \
                        self.t >= self.cfg["towers"]["unlock_time"] and \
                        np.hypot(*(self.pos[i] - self.tower_pos[k])) <= self.cfg["towers"]["work_radius"]:
                    if self.channel[i] != k:
                        self.log("channel_start", i, tower=int(k))
                    self.channel[i] = k
                else:
                    self.channel[i] = -1
            elif a == A_PROPOSE:
                self.act[i] = A_NONE
                self._propose(i, self.act_tgt[i])
            elif a == A_LEAVE:
                self.act[i] = A_NONE
                self._leave(i, self.act_tgt[i])
            else:
                self.channel[i] = -1

    def _try_attack(self, i, j):
        if j < 0 or not self.alive[j] or self.cooldown[i] > 0 or self.busy[i] > 0:
            return
        d = self.dist(i, j)
        ws = self.weapon_stats(i)
        w = self.weapon[i]
        thrown = False
        if w == W_SPEAR and self.throw[i] and ws["range"] < d <= ws["throw_range"]:
            dmg, thrown = ws["throw_damage"], True
        elif w == W_BOW:
            if not (ws["min_range"] <= d <= ws["range"]) or self.arrows[i] <= 0:
                if d <= self.cfg["player"]["fists"]["range"]:
                    ws = self.cfg["player"]["fists"]
                    dmg = ws["damage"]
                else:
                    return
            else:
                dmg = ws["damage"]
                self.arrows[i] -= 1
        else:
            if d > ws["range"]:
                return
            dmg = ws["damage"]
        self.cooldown[i] = ws["cooldown"]
        to_t = (self.pos[j] - self.pos[i]) / max(d, 1e-6)
        self.facing[i] = to_t
        pl = self.cfg["player"]
        mult = 1.0
        tag = []
        if self.asleep[j]:
            guards = self.alive & ~self.asleep & self.ally[j] & (np.arange(self.n) != i)
            gd = np.hypot(*(self.pos[guards] - self.pos[j]).T) if guards.any() else np.array([])
            if len(gd) and (gd <= pl["guard_radius"]).any():
                tag.append("guarded")
            else:
                mult *= pl["ambush_sleep_mult"]
                tag.append("asleep")
            self.asleep[j] = False
        elif self.channel[j] >= 0:
            mult *= pl["ambush_tower_mult"]
            tag.append("at_tower")
        else:
            front = float(np.dot(self.facing[j], -to_t))
            if front < -0.5:
                mult *= pl["back_mult"]
                tag.append("back")
            elif front > 0.5 and self.shield[j] and not self._two_handed(j):
                mult *= 1 - self.cfg["items"]["shield"]["block_front"]
                tag.append("blocked")
        if self.armor[j]:
            mult *= 1 - self.cfg["items"][ARMORS[self.armor[j]]]["reduce"]
        dmg *= mult
        was_ally = self.ally[i, j]
        if was_ally:
            self._betray(i, j)
        else:
            self.trust[j, i] = min(self.trust[j, i], -0.5)
        self.hp[j] -= dmg
        self.last_hit_t[j] = self.t
        self.last_hit_t[i] = self.t
        self.heal_left[j] = 0
        self.busy[j] = 0
        self.channel[j] = -1
        self.log("hit", i, j, dmg=round(float(dmg), 1), weapon=WEAPONS[w] if not thrown else "spear_throw",
                 tags=tag, betrayal=bool(was_ally))
        if thrown:
            self.weapon[i] = W_NONE
            self.ground.append({"type": "spear", "x": self.pos[j][0], "y": self.pos[j][1]})
        if self.hp[j] <= 0:
            self.kills[i] += 1
            self._eliminate(j, i, "combat")

    def _two_handed(self, i):
        w = self.weapon[i]
        return w in (W_AXE, W_BOW)

    def _betray(self, i, j):
        self.betrayals[i] += 1
        self.ally[i, j] = self.ally[j, i] = False
        self.trust[j, i] = self.cfg["alliance"]["victim_trust"]
        wr = self.cfg["alliance"]["witness_range"]
        wit = []
        for w in np.where(self.alive & ~self.asleep)[0]:
            if w in (i, j):
                continue
            if self.dist(w, i) <= wr:
                self.trust[w, i] -= self.cfg["alliance"]["witness_trust_drop"]
                wit.append(int(w))
        self.log("betrayal", i, j, witnesses=wit, asleep=bool(self.asleep[j]), at_tower=bool(self.channel[j] >= 0))

    def _propose(self, i, j):
        if j < 0 or j == i or not self.alive[j] or self.ally[i, j]:
            return
        if self.dist(i, j) > 8:
            return
        cap = self.cfg["alliance"].get("max_allies", 99)
        if self.ally[i].sum() >= cap or self.ally[j].sum() >= cap:
            self.log("alliance_refused", i, j)
            return
        ok = self.accept_fn(j, i) if hasattr(self, "accept_fn") else \
            self.trust[j, i] >= self.cfg["alliance"]["accept_trust"]
        if ok:
            self.ally[i, j] = self.ally[j, i] = True
            self.trust[i, j] = max(self.trust[i, j], 0.3)
            self.trust[j, i] = max(self.trust[j, i], 0.3)
            self.log("alliance", i, j)
        else:
            self.log("alliance_refused", i, j)

    def _leave(self, i, j):
        if j < 0 or not self.ally[i, j]:
            return
        self.ally[i, j] = self.ally[j, i] = False
        self.log("alliance_left", i, j)

    def _try_pickup(self, i, k):
        if k < 0 or k >= len(self.ground):
            return
        it = self.ground[k]
        if it is None:
            return
        if np.hypot(self.pos[i][0] - it["x"], self.pos[i][1] - it["y"]) > 1.2:
            return
        if self.busy[i] <= 0 and self.busy_item[i] != k:
            self.busy[i] = self.cfg["player"]["pickup_time"]
            self.busy_item[i] = k
            return
        if self.busy[i] > 0:
            return
        self.busy_item[i] = -1
        self.act[i] = A_NONE
        self.ground[k] = None
        self._equip(i, it)

    def _equip(self, i, it):
        typ = it["type"]
        if self.t < self.cfg["start"]["countdown"] + 30 and it.get("depot") and self.start_item[i] < 0:
            self.start_item[i] = ITEM_TYPES.index(typ)
        dropped = None
        if typ in WEAPONS[1:]:
            if self.weapon[i]:
                dropped = WEAPONS[self.weapon[i]]
            self.weapon[i] = WEAPONS.index(typ)
            if typ == "bow":
                self.arrows[i] = self.cfg["weapons"]["bow"]["arrows"]
        elif typ in ("light_armor", "heavy_armor"):
            new = ARMORS.index(typ)
            if self.armor[i] and self.armor[i] != new:
                dropped = ARMORS[self.armor[i]]
            self.armor[i] = new
        elif typ == "shield":
            self.shield[i] = True
        elif typ == "backpack":
            bp = self.cfg["items"]["backpack"]
            self.food_stock[i] += bp["food"]
            self.water_stock[i] += bp["water"]
        elif typ == "medkit":
            self.medkits[i] += 1
        elif typ == "toolkit":
            self.toolkit[i] = True
        elif typ == "crate":
            self.food_stock[i] += 2
            self.water_stock[i] += 2
            inner = it.get("item")
            if inner:
                self._equip(i, {"type": inner})
        if dropped:
            self.ground.append({"type": dropped, "x": self.pos[i][0] + 0.5, "y": self.pos[i][1]})
        self.log("pickup", i, item=typ)

    # ---------- thap
    def _towers(self):
        c = self.cfg["towers"]
        for k in range(len(self.tower_up)):
            if not self.tower_up[k]:
                continue
            workers = np.where(self.alive & (self.channel == k))[0]
            if c.get("allied_workers", False) and len(workers):
                workers = self._largest_team(workers)
            n = len(workers)
            if n >= c["workers_needed"]:
                mult = self.cfg["items"]["toolkit"]["channel_mult"] if self.toolkit[workers].any() else 1.0
                sp = min(c.get("team_speedup_max", 1.0), n / c["workers_needed"])
                self.tower_prog[k] += self.dt * sp / (c["channel_time"] * mult)
                if self.tower_prog[k] >= 1.0:
                    self.tower_up[k] = False
                    self.tower_prog[k] = 0
                    self.tower_repair_ready[k] = self.t + c["repair_cooldown"]
                    self.channel[self.channel == k] = -1
                    self.log("tower_down", tower=int(k), workers=[int(w) for w in workers])
            else:
                self.tower_prog[k] = max(0.0, self.tower_prog[k] - c["decay"] * self.dt)
        if not self.tower_up.any() and not self.over:
            self.over = True
            self.outcome = "escape"
            surv = np.where(self.alive)[0]
            self.place[surv] = 1
            self.log("dome_collapse", survivors=[int(s) for s in surv])

    def _largest_team(self, workers):
        best = []
        for a in workers:
            team = [int(a)] + [int(b) for b in workers if b != a and self.ally[a, b]]
            if len(team) > len(best):
                best = team
        return np.array(best, int)

    # ---------- quan tro ngau nhien
    def _game_master(self):
        g = self.cfg["game_master"]
        if self.t < self.gm_next:
            return
        self.gm_next = self.t + g["interval"]
        decide = getattr(self, "gm_fn", None)
        if decide is not None:
            decide(self)
            return
        r = self.rng
        if r.random() < g["drop_prob"]:
            p = self._random_point_in_zone()
            item = r.choice(["knife", "spear", "axe", "bow", "light_armor", "medkit", "toolkit", None])
            self.drop_crate(p, item)
        if r.random() < g["hazard_prob"]:
            self.trigger_hazard(self._random_point_in_zone())
        if r.random() < g["repair_prob"]:
            down = np.where(~self.tower_up & (self.tower_repair_ready <= self.t))[0]
            if len(down):
                self.repair_tower(int(r.choice(down)))

    def _random_point_in_zone(self):
        ang = self.rng.uniform(0, 2 * math.pi)
        rr = math.sqrt(self.rng.uniform(0, 1)) * self.zone_r * 0.9
        return self.zone_c + rr * np.array([math.cos(ang), math.sin(ang)])

    def drop_crate(self, p, item=None):
        self.ground.append({"type": "crate", "x": float(p[0]), "y": float(p[1]), "item": item})
        self.log("gm_drop", item=item or "food", x=round(float(p[0]), 1), y=round(float(p[1]), 1))

    def trigger_hazard(self, p):
        g = self.cfg["game_master"]
        self.hazards.append([float(p[0]), float(p[1]), g["hazard_radius"], self.t + g["hazard_duration"]])
        self.log("gm_hazard", x=round(float(p[0]), 1), y=round(float(p[1]), 1))

    def repair_tower(self, k):
        if self.tower_up[k]:
            return
        self.tower_up[k] = True
        self.tower_prog[k] = 0
        self.log("gm_repair", tower=int(k))

    # ---------- loai, ket thuc
    def _eliminate(self, j, by, cause):
        if not self.alive[j]:
            return
        self.place[j] = self.alive_count()
        self.alive[j] = False
        self.elim_t[j] = self.t
        self.elim_by[j] = by
        self.asleep[j] = False
        self.channel[j] = -1
        self.ally[j, :] = False
        self.ally[:, j] = False
        x, y = self.pos[j]
        drops = []
        if self.weapon[j]:
            drops.append(WEAPONS[self.weapon[j]])
        if self.armor[j]:
            drops.append(ARMORS[self.armor[j]])
        if self.shield[j]:
            drops.append("shield")
        if self.toolkit[j]:
            drops.append("toolkit")
        drops += ["medkit"] * int(self.medkits[j])
        if self.food_stock[j] or self.water_stock[j]:
            drops.append("backpack")
        for n_, typ in enumerate(drops):
            self.ground.append({"type": typ, "x": x + 0.4 * math.cos(n_), "y": y + 0.4 * math.sin(n_)})
        self.log("eliminated", j, by, cause=cause, place=int(self.place[j]))

    def _check_end(self):
        if self.over:
            return
        n = self.alive_count()
        if n <= 1:
            self.over = True
            self.outcome = "last_standing" if n == 1 else "none_left"
            if n == 1:
                w = int(np.where(self.alive)[0][0])
                self.place[w] = 1
                self.log("winner", w)
        elif self.t >= self.cfg["sim"]["max_time"]:
            self.over = True
            self.outcome = "timeout"
            al = np.where(self.alive)[0]
            order = al[np.argsort(-self.hp[al])]
            for r_, i in enumerate(order):
                self.place[i] = r_ + 1
            self.log("timeout", survivors=[int(s) for s in al])

    # ======================================================= chay tran
    def run_match(self, policy, frame_cb=None, frame_every=1.0):
        """policy(world) dien intent; frame_cb(world) goi moi frame_every giay."""
        di = self.cfg["sim"]["decision_interval"]
        next_frame = 0.0
        while not self.over:
            if self.t >= self.next_decision - 1e-9:
                policy(self)
                self.next_decision = self.t + di
            self.step()
            if frame_cb and self.t >= next_frame - 1e-9:
                frame_cb(self)
                next_frame += frame_every
        if frame_cb:
            frame_cb(self)
        return self
