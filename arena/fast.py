"""Engine dau truong ban nhanh (Numba) cho huan luyen.

Cung luat choi voi arena/world.py (ban Python de doc va thu bot), nhung moi
thu la mang so de Numba bien dich. Nguoi choi la mang no-ron nho: moi
decision_interval giay, moi nguoi nhin quan sat OBS_DIM so, chon mot huong di
(MOVE_N) va mot hanh dong (ACT_N).
"""
import math

import numpy as np
from numba import njit

from .world import World

# ---------------- chi so tham so ----------------
_P_NAMES = """dt deci maxt daylen nightlen dome_r cx cy countdown camp_trust
hp walk run stam stam_cost stam_regen hunger_decay thirst_decay starve regen eat drink
fatigue_rate sleep_rec pickup_t view forest_view amb_sleep amb_tower back guard_r
light_red heavy_red heavy_slow heavy_stam shield_block bp_food bp_water med_heal med_dur tool_mult
arrows shrink_t out_dmg tow_n work_n work_r chan_t unlock tow_decay repair_cd
wit_r wit_drop victim_trust gm_int drop_p haz_p rep_p haz_r haz_dmg haz_dur
lake_x lake_y lake_r food_per_node food_regrow camp_allied accept_floor tower_allied team_speedup max_allies gm_drop_cd gm_haz_cd gm_rep_cd""".split()
PI = {n: k for k, n in enumerate(_P_NAMES)}
for _n, _k in PI.items():
    globals()["P_" + _n.upper()] = _k

# vu khi: 0 tay khong, 1 dao, 2 giao, 3 riu, 4 cung
WT_DMG, WT_RANGE, WT_CD, WT_SLOW, WT_TWO, WT_MIN, WT_TDMG, WT_TRANGE = range(8)
# loai vat pham
IT_KNIFE, IT_SPEAR, IT_AXE, IT_BOW, IT_LIGHT, IT_HEAVY, IT_SHIELD, IT_BACKPACK, IT_MEDKIT, IT_TOOLKIT, IT_CRATE = range(11)
ITEM_NAMES = ["knife", "spear", "axe", "bow", "light_armor", "heavy_armor", "shield", "backpack", "medkit",
              "toolkit", "crate"]
# su kien
EV_NAMES = ["gong", "hit", "eliminated", "betrayal", "alliance", "alliance_refused", "pickup", "sleep",
            "channel_start", "tower_down", "gm_repair", "gm_drop", "gm_hazard", "zone_shrink", "dome_collapse",
            "winner", "timeout", "medkit"]
(EV_GONG, EV_HIT, EV_ELIM, EV_BETRAY, EV_ALLY, EV_REFUSE, EV_PICKUP, EV_SLEEP, EV_CHAN, EV_TDOWN, EV_REPAIR,
 EV_DROP, EV_HAZARD, EV_ZONE, EV_ESCAPE, EV_WIN, EV_TIMEOUT, EV_MEDKIT) = range(18)

# huong di
MOVE_NAMES = ["stay", "to_enemy", "from_enemy", "to_ally", "to_item", "to_depot", "to_forest", "to_water",
              "to_food", "to_tower", "to_zone"]
ACT_NAMES = ["none", "attack_enemy", "attack_ally", "pickup", "sleep", "channel", "propose", "throw"]
MOVE_N = len(MOVE_NAMES)
ACT_N = len(ACT_NAMES)
OBS_DIM = 53
HID = 32
OUT_DIM = MOVE_N + 1 + ACT_N
N_W1 = OBS_DIM * HID
N_W2 = HID * OUT_DIM
GENOME = N_W1 + HID + N_W2 + OUT_DIM + 1     # +1 gen "nguong tin nguoi" (accept threshold)
GENE_ACCEPT = GENOME - 1

# quan tro hoc duoc
GM_OBS = 28
GM_HID = 16
GM_HEADS = (7, 4, 7, 5)       # noi tha tiep te, mon do, noi dat hiem hoa, sua thap
GM_OUT = sum(GM_HEADS)
GM_GENOME = GM_OBS * GM_HID + GM_HID + GM_HID * GM_OUT + GM_OUT
GS_NAMES = ["drops", "drops_at_tower", "drops_at_cluster", "hazards", "hazards_at_tower", "hazards_at_cluster",
            "repairs", "tower_hits", "drop_weapon", "drop_toolkit"]

MAXG = 320
MAXE = 30000
MAXH = 8


def build_params(cfg):
    s, m, st, p, it = cfg["sim"], cfg["map"], cfg["start"], cfg["player"], cfg["items"]
    z, t, a, g = cfg["zone"], cfg["towers"], cfg["alliance"], cfg["game_master"]
    v = dict(dt=s["dt"], deci=s["decision_interval"], maxt=s["max_time"], daylen=s["day_length"],
             nightlen=s["night_length"], dome_r=m["dome_radius"], cx=m["size"] / 2, cy=m["size"] / 2,
             countdown=st["countdown"], camp_trust=st["camp_trust"],
             hp=p["hp"], walk=p["walk_speed"], run=p["run_speed"], stam=p["stamina"],
             stam_cost=p["stamina_run_cost"], stam_regen=p["stamina_regen"], hunger_decay=p["hunger_decay"],
             thirst_decay=p["thirst_decay"], starve=p["starving_damage"], regen=p["regen"], eat=p["eat_amount"],
             drink=p["drink_amount"], fatigue_rate=p["fatigue_rate"], sleep_rec=p["sleep_recovery"],
             pickup_t=p["pickup_time"], view=p["view_range"], forest_view=p["forest_view_range"],
             amb_sleep=p["ambush_sleep_mult"], amb_tower=p["ambush_tower_mult"], back=p["back_mult"],
             guard_r=p["guard_radius"],
             light_red=it["light_armor"]["reduce"], heavy_red=it["heavy_armor"]["reduce"],
             heavy_slow=it["heavy_armor"]["slow"], heavy_stam=it["heavy_armor"]["stamina_mult"],
             shield_block=it["shield"]["block_front"], bp_food=it["backpack"]["food"],
             bp_water=it["backpack"]["water"], med_heal=it["medkit"]["heal"], med_dur=it["medkit"]["duration"],
             tool_mult=it["toolkit"]["channel_mult"], arrows=cfg["weapons"]["bow"]["arrows"],
             shrink_t=z["shrink_time"], out_dmg=z["outside_damage"],
             tow_n=t["count"], work_n=t["workers_needed"], work_r=t["work_radius"], chan_t=t["channel_time"],
             unlock=t["unlock_time"], tow_decay=t["decay"], repair_cd=t["repair_cooldown"],
             wit_r=a["witness_range"], wit_drop=a["witness_trust_drop"], victim_trust=a["victim_trust"],
             gm_int=g["interval"], drop_p=g["drop_prob"], haz_p=g["hazard_prob"], rep_p=g["repair_prob"],
             haz_r=g["hazard_radius"], haz_dmg=g["hazard_damage"], haz_dur=g["hazard_duration"],
             lake_x=m["lake"]["x"], lake_y=m["lake"]["y"], lake_r=m["lake"]["r"],
             food_per_node=m["food_per_node"], food_regrow=m["food_regrow"],
             camp_allied=1.0 if st.get("camp_allied", True) else 0.0,
             accept_floor=a.get("accept_floor", -1.0),
             tower_allied=1.0 if t.get("allied_workers", False) else 0.0,
             team_speedup=t.get("team_speedup_max", 1.0),
             max_allies=a.get("max_allies", 99),
             gm_drop_cd=g.get("learned_drop_cooldown", 100), gm_haz_cd=g.get("learned_hazard_cooldown", 150),
             gm_rep_cd=g.get("learned_repair_cooldown", 200))
    P = np.array([float(v[n]) for n in _P_NAMES])
    WT = np.zeros((5, 8))
    WT[0, WT_DMG], WT[0, WT_RANGE], WT[0, WT_CD] = p["fists"]["damage"], p["fists"]["range"], p["fists"]["cooldown"]
    for k, name in enumerate(["knife", "spear", "axe", "bow"]):
        w = cfg["weapons"][name]
        WT[k + 1] = [w["damage"], w["range"], w["cooldown"], w.get("slow", 0.0), 1.0 if w.get("two_handed") else 0.0,
                     w.get("min_range", 0.0), w.get("throw_damage", 0.0), w.get("throw_range", 0.0)]
    ZS = np.array(z["schedule"], dtype=np.float64)
    return P, WT, ZS


def build_layout(cfg, seed):
    """Dung World (ban Python) de sinh ban do, buc, kho va thap y het nhau cho moi seed."""
    w = World(cfg, seed=seed)
    gt = np.full(MAXG, -1, np.int64)
    gx = np.zeros(MAXG)
    gy = np.zeros(MAXG)
    for k, it in enumerate(w.ground):
        gt[k] = ITEM_NAMES.index(it["type"])
        gx[k], gy[k] = it["x"], it["y"]
    return dict(pos=w.pos.copy(), camp=w.camp.astype(np.int64), forests=w.forests.copy(), springs=w.springs.copy(),
                food_pos=w.food_pos.copy(), tower_pos=w.tower_pos.copy(), gt=gt, gx=gx, gy=gy,
                n_ground=len(w.ground), fatigue=w.fatigue.copy())


# ===================================================== njit
@njit(cache=True)
def _hyp(x, y):
    return math.sqrt(x * x + y * y)


@njit(cache=True)
def _in_forest(x, y, F):
    for k in range(F.shape[0]):
        if _hyp(x - F[k, 0], y - F[k, 1]) < F[k, 2]:
            return True
    return False


@njit(cache=True)
def _log(E, ne, t, kind, a, b, v1, v2):
    if ne < E.shape[0]:
        E[ne, 0] = t
        E[ne, 1] = kind
        E[ne, 2] = a
        E[ne, 3] = b
        E[ne, 4] = v1
        E[ne, 5] = v2
    return ne + 1


@njit(cache=True)
def _wrank(w):
    # tay khong 0, cung 1, dao 2, giao 3, riu 4
    if w == 4:
        return 1
    if w == 1:
        return 2
    if w == 2:
        return 3
    if w == 3:
        return 4
    return 0


@njit(cache=True)
def _item_value(i, typ, weapon, armor, shield, stock, medkits, toolkit):
    if typ == IT_CRATE:
        return 1.0
    if typ <= IT_BOW:
        r_new = _wrank(typ + 1)
        return 1.0 if r_new > _wrank(weapon[i]) else 0.0
    if typ == IT_LIGHT:
        return 0.9 if armor[i] < 1 else 0.0
    if typ == IT_HEAVY:
        return 0.9 if armor[i] < 2 else 0.0
    if typ == IT_SHIELD:
        return 0.5 if not shield[i] else 0.0
    if typ == IT_BACKPACK:
        return 0.8 if stock[i] < 3 else 0.2
    if typ == IT_MEDKIT:
        return 0.6 if medkits[i] < 2 else 0.0
    if typ == IT_TOOLKIT:
        return 0.7 if not toolkit[i] else 0.0
    return 0.0


@njit(cache=True)
def run_match(P, WT, ZS, pos0, camp, forests, springs, food_pos, tower_pos, gt0, gx0, gy0, n_ground0, fatigue0,
              genomes, seed, record, gm_mode, gm_genome):
    np.random.seed(seed)
    # trang thai quan tro hoc duoc: [lan tha ke tiep, hiem hoa ke tiep, sua ke tiep, so phan boi]
    gm_state = np.zeros(4)
    GS = np.zeros(10)   # thong ke quan tro: xem GS_NAMES
    N = pos0.shape[0]
    dt = P[P_DT]
    cx, cy = P[P_CX], P[P_CY]
    # ---------------- trang thai
    pos = pos0.copy()
    fx = np.empty(N)
    fy = np.empty(N)
    for i in range(N):
        d = _hyp(cx - pos[i, 0], cy - pos[i, 1])
        if d < 1e-6:
            fx[i], fy[i] = 1.0, 0.0
        else:
            fx[i] = (cx - pos[i, 0]) / d
            fy[i] = (cy - pos[i, 1]) / d
    hp = np.full(N, P[P_HP])
    alive = np.ones(N, np.bool_)
    stam = np.full(N, P[P_STAM])
    hunger = np.full(N, 100.0)
    thirst = np.full(N, 100.0)
    fatigue = fatigue0.copy()
    asleep = np.zeros(N, np.bool_)
    weapon = np.zeros(N, np.int64)
    arrows = np.zeros(N, np.int64)
    armor = np.zeros(N, np.int64)
    shield = np.zeros(N, np.bool_)
    food_s = np.zeros(N, np.int64)
    water_s = np.zeros(N, np.int64)
    stock = np.zeros(N, np.int64)
    medkits = np.zeros(N, np.int64)
    toolkit = np.zeros(N, np.bool_)
    cool = np.zeros(N)
    busy = np.zeros(N)
    busy_item = np.full(N, -1, np.int64)
    heal_left = np.zeros(N)
    channel = np.full(N, -1, np.int64)
    last_hit = np.full(N, -99.0)
    place = np.zeros(N, np.int64)
    kills = np.zeros(N, np.int64)
    betr = np.zeros(N, np.int64)
    rushed = np.zeros(N, np.bool_)
    start_item = np.full(N, -1, np.int64)
    chan_time = np.zeros(N)
    tdowns = np.zeros(N, np.int64)        # so thap moi nguoi da gop tay tat
    last_chan_log = np.full(N, -99.0)
    elim_t = np.full(N, -1.0)
    ally = np.zeros((N, N), np.bool_)
    trust = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j and camp[i] == camp[j]:
                ally[i, j] = P[P_CAMP_ALLIED] > 0.5
                trust[i, j] = P[P_CAMP_TRUST]
        trust[i, i] = 1.0
    # y dinh
    tgx = pos[:, 0].copy()
    tgy = pos[:, 1].copy()
    runf = np.zeros(N, np.bool_)
    act = np.zeros(N, np.int64)
    act_tgt = np.full(N, -1, np.int64)
    # vat pham mat dat
    gt = gt0.copy()
    gx = gx0.copy()
    gy = gy0.copy()
    gin = np.full(MAXG, -1, np.int64)       # vat pham ben trong thung tiep te
    gdepot = np.zeros(MAXG, np.bool_)
    for k in range(n_ground0):
        gdepot[k] = True
    ng = n_ground0
    # thuc an
    NF = food_pos.shape[0]
    famt = np.full(NF, int(P[P_FOOD_PER_NODE]), np.int64)
    ftimer = np.zeros(NF)
    # vung an toan
    zcx, zcy, zr = cx, cy, ZS[0, 1]
    zfx, zfy, zfr = zcx, zcy, zr
    ztx, zty, ztr = zcx, zcy, zr
    zstep = 0
    zt0 = 0.0
    # thap
    NT = tower_pos.shape[0]
    tup = np.ones(NT, np.bool_)
    tprog = np.zeros(NT)
    trep = np.zeros(NT)
    # hiem hoa
    hz = np.zeros((MAXH, 4))     # x, y, r, t_end
    # log
    E = np.zeros((MAXE, 6))
    ne = 0
    # ghi lai
    NFR = int(P[P_MAXT] + P[P_COUNTDOWN]) + 3
    if record:
        R_pos = np.zeros((NFR, N, 2), np.float32)
        R_hp = np.zeros((NFR, N), np.float32)
        R_flag = np.zeros((NFR, N), np.int32)
        R_ally = np.zeros((NFR, N, N), np.bool_)
        R_tow = np.zeros((NFR, NT, 2), np.float32)
        R_zone = np.zeros((NFR, 3), np.float32)
        R_haz = np.zeros((NFR, MAXH, 3), np.float32)
        R_gal = np.zeros((NFR, MAXG), np.bool_)
        R_face = np.zeros((NFR, N, 2), np.float32)
    else:
        R_pos = np.zeros((1, N, 2), np.float32)
        R_hp = np.zeros((1, N), np.float32)
        R_flag = np.zeros((1, N), np.int32)
        R_ally = np.zeros((1, N, N), np.bool_)
        R_tow = np.zeros((1, NT, 2), np.float32)
        R_zone = np.zeros((1, 3), np.float32)
        R_haz = np.zeros((1, MAXH, 3), np.float32)
        R_gal = np.zeros((1, MAXG), np.bool_)
        R_face = np.zeros((1, N, 2), np.float32)
    nfr = 0
    next_frame = 0.0

    obs = np.zeros(OBS_DIM)
    hid = np.zeros(HID)
    out = np.zeros(OUT_DIM)
    infor = np.zeros(N, np.bool_)
    t = 0.0
    next_dec = 0.0
    gm_next = P[P_GM_INT]
    over = False
    outcome = 0      # 1 last_standing, 2 escape, 3 timeout, 4 none_left
    n_alive = N
    gong = False
    cd = P[P_COUNTDOWN]
    daylen = P[P_DAYLEN]

    while not over:
        night = (t % daylen) >= daylen - P[P_NIGHTLEN]
        # ===================================== ghi khung hinh
        if record and t >= next_frame - 1e-9 and nfr < NFR:
            for i in range(N):
                R_pos[nfr, i, 0] = pos[i, 0]
                R_pos[nfr, i, 1] = pos[i, 1]
                R_face[nfr, i, 0] = fx[i]
                R_face[nfr, i, 1] = fy[i]
                R_hp[nfr, i] = hp[i]
                f = 0
                if alive[i]:
                    f |= 1
                if asleep[i]:
                    f |= 2
                if channel[i] >= 0:
                    f |= 4
                f |= weapon[i] << 3
                f |= armor[i] << 6
                if shield[i]:
                    f |= 256
                if toolkit[i]:
                    f |= 512
                R_flag[nfr, i] = f
                for j in range(N):
                    R_ally[nfr, i, j] = ally[i, j]
            for k in range(NT):
                R_tow[nfr, k, 0] = 1.0 if tup[k] else 0.0
                R_tow[nfr, k, 1] = tprog[k]
            R_zone[nfr, 0], R_zone[nfr, 1], R_zone[nfr, 2] = zcx, zcy, zr
            for h in range(MAXH):
                if hz[h, 3] > t:
                    R_haz[nfr, h, 0], R_haz[nfr, h, 1], R_haz[nfr, h, 2] = hz[h, 0], hz[h, 1], hz[h, 2]
            for k in range(ng):
                R_gal[nfr, k] = gt[k] >= 0
            nfr += 1
            next_frame += 1.0

        if t < cd:
            t += dt
            continue
        if not gong:
            gong = True
            ne = _log(E, ne, t, EV_GONG, -1, -1, 0, 0)

        # ===================================== quyet dinh (mang no-ron)
        if t >= next_dec - 1e-9:
            next_dec = t + P[P_DECI]
            for i in range(N):
                infor[i] = _in_forest(pos[i, 0], pos[i, 1], forests)
            for i in range(N):
                if not alive[i] or asleep[i]:
                    continue
                g = genomes[i]
                # --- tim ke thu gan nhat nhin thay, dong minh gan nhat
                be, bed = -1, 1e9
                ba, bad = -1, 1e9
                nally = 0
                for j in range(N):
                    if j == i or not alive[j]:
                        continue
                    d = _hyp(pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1])
                    if ally[i, j]:
                        nally += 1
                        if d < bad and d < 40:
                            ba, bad = j, d
                    else:
                        rng_v = P[P_FOREST_VIEW] if infor[j] else P[P_VIEW]
                        if night:
                            rng_v *= 0.6
                        if d <= rng_v and d < bed:
                            be, bed = j, d
                # --- vat pham dang muon gan nhat
                bi, bid, biv = -1, 1e9, 0.0
                for k in range(ng):
                    if gt[k] < 0:
                        continue
                    d = _hyp(gx[k] - pos[i, 0], gy[k] - pos[i, 1])
                    if d > 20:
                        continue
                    v = _item_value(i, gt[k], weapon, armor, shield, stock, medkits, toolkit)
                    if v <= 0:
                        continue
                    sc = v / (1.0 + d / 6.0)
                    if bi < 0 or sc > biv / (1.0 + bid / 6.0):
                        bi, bid, biv = k, d, v
                # --- thap hen chung: thap con dung, trong vung, gan tam vung nhat
                bt, btz = -1, 1e9
                for k in range(NT):
                    if not tup[k]:
                        continue
                    dz = _hyp(tower_pos[k, 0] - zcx, tower_pos[k, 1] - zcy)
                    if dz < zr - 1 and dz < btz:
                        bt, btz = k, dz
                nwork = 0
                if bt >= 0:
                    for j in range(N):
                        if alive[j] and channel[j] == bt:
                            nwork += 1
                # --- hiem hoa gan
                hzn = 0.0
                for h in range(MAXH):
                    if hz[h, 3] > t and _hyp(pos[i, 0] - hz[h, 0], pos[i, 1] - hz[h, 1]) < hz[h, 2] + 2:
                        hzn = 1.0
                # --- quan sat
                dzc = _hyp(pos[i, 0] - zcx, pos[i, 1] - zcy)
                o = 0
                obs[0] = hp[i] / 100.0
                obs[1] = stam[i] / 100.0
                obs[2] = hunger[i] / 100.0
                obs[3] = thirst[i] / 100.0
                obs[4] = fatigue[i] / 100.0
                obs[5] = 1.0 if night else 0.0
                obs[6] = (t % daylen) / daylen
                obs[7] = n_alive / N
                ntu = 0
                for k in range(NT):
                    if tup[k]:
                        ntu += 1
                obs[8] = ntu / NT
                obs[9] = 1.0 if t >= P[P_UNLOCK] else 0.0
                obs[10] = min(1.0, max(-1.0, (zr - dzc) / 20.0))
                obs[11] = 1.0 if dzc > zr else 0.0
                for k in range(5):
                    obs[12 + k] = 1.0 if weapon[i] == k else 0.0
                obs[17] = armor[i] / 2.0
                obs[18] = 1.0 if shield[i] else 0.0
                obs[19] = min(1.0, (food_s[i] + water_s[i]) / 4.0)
                obs[20] = min(1.0, medkits[i] / 2.0)
                obs[21] = 1.0 if toolkit[i] else 0.0
                obs[22] = 1.0 if t - last_hit[i] < 3 else 0.0
                obs[23] = 1.0 if infor[i] else 0.0
                obs[24] = hzn
                obs[25] = 1.0 if channel[i] >= 0 else 0.0
                obs[26] = min(1.0, nally / 4.0)
                if be >= 0:
                    obs[27] = 1.0
                    obs[28] = bed / 18.0
                    obs[29] = hp[be] / 100.0
                    obs[30] = _wrank(weapon[be]) / 4.0
                    obs[31] = armor[be] / 2.0
                    obs[32] = 1.0 if asleep[be] else 0.0
                    obs[33] = 1.0 if channel[be] >= 0 else 0.0
                    obs[34] = trust[i, be]
                else:
                    for k in range(27, 35):
                        obs[k] = 0.0
                if ba >= 0:
                    obs[35] = 1.0
                    obs[36] = bad / 18.0
                    obs[37] = hp[ba] / 100.0
                    obs[38] = 1.0 if asleep[ba] else 0.0
                    obs[39] = 1.0 if channel[ba] >= 0 else 0.0
                    obs[40] = _wrank(weapon[ba]) / 4.0
                else:
                    for k in range(35, 41):
                        obs[k] = 0.0
                if bi >= 0:
                    obs[41] = 1.0
                    obs[42] = bid / 20.0
                    obs[43] = biv
                else:
                    obs[41], obs[42], obs[43] = 0.0, 0.0, 0.0
                if bt >= 0 and t >= P[P_UNLOCK] - 30:
                    obs[44] = 1.0
                    obs[45] = _hyp(tower_pos[bt, 0] - pos[i, 0], tower_pos[bt, 1] - pos[i, 1]) / 50.0
                    obs[46] = min(1.0, nwork / P[P_WORK_N])
                    obs[47] = tprog[bt]
                else:
                    obs[44], obs[45], obs[46], obs[47] = 0.0, 0.0, 0.0, 0.0
                obs[48] = _hyp(pos[i, 0] - cx, pos[i, 1] - cy) / 30.0
                obs[49] = 1.0
                obs[50] = g[GENE_ACCEPT]
                # ty le nguoi dang pha thap hen chung la dong minh cua minh
                if bt >= 0 and nwork > 0:
                    na = 0
                    for j in range(N):
                        if alive[j] and channel[j] == bt and ally[i, j]:
                            na += 1
                    obs[51] = na / nwork
                else:
                    obs[51] = 0.0
                # danh tieng: nguoi khac tin minh trung binh bao nhieu
                rs = 0.0
                for j in range(N):
                    if j != i and alive[j]:
                        rs += trust[j, i]
                obs[52] = rs / max(1, n_alive - 1)
                # --- mang no-ron
                for h in range(HID):
                    s = g[N_W1 + h]
                    for k in range(OBS_DIM):
                        s += obs[k] * g[k * HID + h]
                    hid[h] = math.tanh(s)
                b2 = N_W1 + HID
                b3 = b2 + N_W2
                for q in range(OUT_DIM):
                    s = g[b3 + q]
                    for h in range(HID):
                        s += hid[h] * g[b2 + h * OUT_DIM + q]
                    out[q] = s
                mv = 0
                for q in range(1, MOVE_N):
                    if out[q] > out[mv]:
                        mv = q
                runf[i] = out[MOVE_N] > 0
                ac = 0
                for q in range(1, ACT_N):
                    if out[MOVE_N + 1 + q] > out[MOVE_N + 1 + ac]:
                        ac = q
                # --- dich huong di thanh diem dich
                tx, ty = pos[i, 0], pos[i, 1]
                if mv == 1 and be >= 0:
                    tx, ty = pos[be, 0], pos[be, 1]
                elif mv == 2 and be >= 0:
                    tx = pos[i, 0] + (pos[i, 0] - pos[be, 0]) / max(bed, 1e-6) * 10
                    ty = pos[i, 1] + (pos[i, 1] - pos[be, 1]) / max(bed, 1e-6) * 10
                elif mv == 3 and ba >= 0:
                    tx, ty = pos[ba, 0], pos[ba, 1]
                elif mv == 4 and bi >= 0:
                    tx, ty = gx[bi], gy[bi]
                elif mv == 5:
                    tx, ty = cx, cy
                elif mv == 6:
                    bd = 1e9
                    for k in range(forests.shape[0]):
                        d = _hyp(forests[k, 0] - pos[i, 0], forests[k, 1] - pos[i, 1])
                        if d < bd:
                            bd = d
                            tx, ty = forests[k, 0], forests[k, 1]
                elif mv == 7:
                    vx, vy = pos[i, 0] - P[P_LAKE_X], pos[i, 1] - P[P_LAKE_Y]
                    dl = max(_hyp(vx, vy), 1e-6)
                    tx = P[P_LAKE_X] + vx / dl * (P[P_LAKE_R] + 0.8)
                    ty = P[P_LAKE_Y] + vy / dl * (P[P_LAKE_R] + 0.8)
                    bd = dl - P[P_LAKE_R]
                    for k in range(springs.shape[0]):
                        d = _hyp(springs[k, 0] - pos[i, 0], springs[k, 1] - pos[i, 1])
                        if d < bd:
                            bd = d
                            tx, ty = springs[k, 0], springs[k, 1]
                elif mv == 8:
                    bd = 1e9
                    for k in range(NF):
                        if famt[k] <= 0:
                            continue
                        d = _hyp(food_pos[k, 0] - pos[i, 0], food_pos[k, 1] - pos[i, 1])
                        if d < bd:
                            bd = d
                            tx, ty = food_pos[k, 0], food_pos[k, 1]
                elif mv == 9 and bt >= 0:
                    ang = (i * 2.4) % (2 * math.pi)
                    tx = tower_pos[bt, 0] + 1.3 * math.cos(ang)
                    ty = tower_pos[bt, 1] + 1.3 * math.sin(ang)
                elif mv == 10:
                    tx, ty = ztx, zty
                tgx[i], tgy[i] = tx, ty
                # --- hanh dong
                act[i] = 0
                act_tgt[i] = -1
                if ac == 1 and be >= 0:
                    act[i], act_tgt[i] = 1, be
                elif ac == 7 and be >= 0:
                    act[i], act_tgt[i] = 7, be
                elif ac == 2 and ba >= 0:
                    act[i], act_tgt[i] = 2, ba
                elif ac == 3 and bi >= 0:
                    act[i], act_tgt[i] = 3, bi
                elif ac == 4:
                    act[i] = 4
                elif ac == 5 and bt >= 0:
                    act[i], act_tgt[i] = 5, bt
                elif ac == 6 and be >= 0:
                    act[i], act_tgt[i] = 6, be
                if t - cd < 30 and _hyp(pos[i, 0] - cx, pos[i, 1] - cy) < 8:
                    rushed[i] = True

        # ===================================== di chuyen
        for i in range(N):
            if not alive[i] or asleep[i] or busy[i] > 0 or channel[i] >= 0:
                continue
            vx, vy = tgx[i] - pos[i, 0], tgy[i] - pos[i, 1]
            d = _hyp(vx, vy)
            if d <= 0.3:
                stam[i] = min(P[P_STAM], stam[i] + P[P_STAM_REGEN] * dt)
                continue
            slow = 0.0
            if weapon[i] == 3:
                slow += WT[3, WT_SLOW]
            if armor[i] == 2:
                slow += P[P_HEAVY_SLOW]
            r_on = runf[i] and stam[i] > 5
            sp = (P[P_RUN] if r_on else P[P_WALK]) * (1 - slow)
            if r_on:
                stam[i] -= P[P_STAM_COST] * (P[P_HEAVY_STAM] if armor[i] == 2 else 1.0) * dt
            else:
                stam[i] = min(P[P_STAM], stam[i] + P[P_STAM_REGEN] * dt)
            st_ = min(sp * dt, d)
            fx[i], fy[i] = vx / d, vy / d
            pos[i, 0] += fx[i] * st_
            pos[i, 1] += fy[i] * st_
        # tach nguoi chong nhau
        for i in range(N):
            if not alive[i]:
                continue
            for j in range(i + 1, N):
                if not alive[j]:
                    continue
                dx, dy = pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]
                d = _hyp(dx, dy)
                if d < 0.7:
                    if d < 1e-6:
                        dx, dy, d = 1.0, 0.0, 1.0
                    push = (0.7 - d) * 0.5
                    pos[i, 0] += dx / d * push
                    pos[i, 1] += dy / d * push
                    pos[j, 0] -= dx / d * push
                    pos[j, 1] -= dy / d * push
        for i in range(N):
            if not alive[i]:
                continue
            vx, vy = pos[i, 0] - P[P_LAKE_X], pos[i, 1] - P[P_LAKE_Y]
            d = _hyp(vx, vy)
            if d < P[P_LAKE_R]:
                pos[i, 0] = P[P_LAKE_X] + vx / max(d, 1e-6) * P[P_LAKE_R]
                pos[i, 1] = P[P_LAKE_Y] + vy / max(d, 1e-6) * P[P_LAKE_R]
            for k in range(NT):
                vx, vy = pos[i, 0] - tower_pos[k, 0], pos[i, 1] - tower_pos[k, 1]
                d = _hyp(vx, vy)
                if d < 1.0:
                    pos[i, 0] = tower_pos[k, 0] + vx / max(d, 1e-6)
                    pos[i, 1] = tower_pos[k, 1] + vy / max(d, 1e-6)
            vx, vy = pos[i, 0] - cx, pos[i, 1] - cy
            d = _hyp(vx, vy)
            if d > P[P_DOME_R] - 0.5:
                pos[i, 0] = cx + vx / d * (P[P_DOME_R] - 0.5)
                pos[i, 1] = cy + vy / d * (P[P_DOME_R] - 0.5)

        # ===================================== nhu cau
        for i in range(N):
            if not alive[i]:
                continue
            hunger[i] = max(0.0, hunger[i] - P[P_HUNGER_DECAY] * dt)
            thirst[i] = max(0.0, thirst[i] - P[P_THIRST_DECAY] * dt)
            if hunger[i] < 35 and food_s[i] > 0:
                food_s[i] -= 1
                hunger[i] = min(100.0, hunger[i] + P[P_EAT])
            if thirst[i] < 35 and water_s[i] > 0:
                water_s[i] -= 1
                thirst[i] = min(100.0, thirst[i] + P[P_DRINK])
            stock[i] = food_s[i] + water_s[i]
            if not asleep[i]:
                if hunger[i] < 80:
                    for k in range(NF):
                        if famt[k] > 0 and _hyp(food_pos[k, 0] - pos[i, 0], food_pos[k, 1] - pos[i, 1]) < 1.5:
                            famt[k] -= 1
                            hunger[i] = min(100.0, hunger[i] + P[P_EAT])
                            break
                if thirst[i] < 80:
                    nw = _hyp(pos[i, 0] - P[P_LAKE_X], pos[i, 1] - P[P_LAKE_Y]) < P[P_LAKE_R] + 2.0
                    if not nw:
                        for k in range(springs.shape[0]):
                            if _hyp(springs[k, 0] - pos[i, 0], springs[k, 1] - pos[i, 1]) < 2.0:
                                nw = True
                                break
                    if nw:
                        thirst[i] = min(100.0, thirst[i] + P[P_DRINK] * dt / 2.0)
            if hunger[i] <= 0 or thirst[i] <= 0:
                hp[i] -= P[P_STARVE] * dt
            elif hunger[i] > 50 and thirst[i] > 50:
                hp[i] = min(P[P_HP], hp[i] + P[P_REGEN] * dt)
            if heal_left[i] > 0:
                a_ = min(heal_left[i], P[P_MED_HEAL] / P[P_MED_DUR] * dt)
                hp[i] = min(P[P_HP], hp[i] + a_)
                heal_left[i] -= a_
            if medkits[i] > 0 and hp[i] < 45 and heal_left[i] <= 0 and t - last_hit[i] > 4:
                medkits[i] -= 1
                heal_left[i] = P[P_MED_HEAL]
                busy[i] = max(busy[i], P[P_MED_DUR])
                ne = _log(E, ne, t, EV_MEDKIT, i, -1, 0, 0)
            if asleep[i]:
                fatigue[i] = max(0.0, fatigue[i] - P[P_SLEEP_REC] * dt)
                if fatigue[i] <= 2:
                    asleep[i] = False
            else:
                fatigue[i] += P[P_FATIGUE_RATE] * dt
                if fatigue[i] >= 100:
                    asleep[i] = True
                    channel[i] = -1
                    ne = _log(E, ne, t, EV_SLEEP, i, -1, 1, 0)
            busy[i] = max(0.0, busy[i] - dt)
        for k in range(NF):
            if famt[k] < P[P_FOOD_PER_NODE]:
                ftimer[k] += dt
                if ftimer[k] >= P[P_FOOD_REGROW]:
                    famt[k] += 1
                    ftimer[k] = 0.0

        # ===================================== vung an toan
        if zstep + 1 < ZS.shape[0] and t >= ZS[zstep + 1, 0]:
            zstep += 1
            zfx, zfy, zfr = zcx, zcy, zr
            nr = ZS[zstep, 1]
            off = max(0.0, zr - nr)
            ang = np.random.uniform(0, 2 * math.pi)
            rr = np.random.uniform(0, off * 0.6)
            ztx, zty, ztr = zcx + rr * math.cos(ang), zcy + rr * math.sin(ang), nr
            zt0 = t
            ne = _log(E, ne, t, EV_ZONE, -1, -1, nr, 0)
        if zstep > 0:
            kk = min(1.0, (t - zt0) / P[P_SHRINK_T])
            zcx = zfx + (ztx - zfx) * kk
            zcy = zfy + (zty - zfy) * kk
            zr = zfr + (ztr - zfr) * kk
        # sat thuong moi truong
        for i in range(N):
            if not alive[i]:
                continue
            cause = -1
            if _hyp(pos[i, 0] - zcx, pos[i, 1] - zcy) > zr:
                hp[i] -= P[P_OUT_DMG] * dt
                cause = 1
            for h in range(MAXH):
                if hz[h, 3] > t and _hyp(pos[i, 0] - hz[h, 0], pos[i, 1] - hz[h, 1]) < hz[h, 2]:
                    hp[i] -= P[P_HAZ_DMG] * dt
                    cause = 2
            if hp[i] <= 0:
                if cause < 0:
                    cause = 3
                # ---- loai (moi truong)
                place[i] = n_alive
                alive[i] = False
                n_alive -= 1
                elim_t[i] = t
                asleep[i] = False
                channel[i] = -1
                for j in range(N):
                    ally[i, j] = False
                    ally[j, i] = False
                ne = _log(E, ne, t, EV_ELIM, i, -1, cause, place[i])
                ng = _drop_all(i, pos, weapon, armor, shield, toolkit, medkits, food_s, water_s, gt, gx, gy, gin,
                               ng)

        # ===================================== hanh dong
        for i in range(N):
            cool[i] = max(0.0, cool[i] - dt)
        for i in range(N):
            if not alive[i] or asleep[i]:
                continue
            a = act[i]
            if a == 1 or a == 2 or a == 7:
                channel[i] = -1
                j = act_tgt[i]
                if j < 0 or not alive[j] or cool[i] > 0 or busy[i] > 0:
                    continue
                if a == 2 and not ally[i, j]:
                    continue
                d = _hyp(pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1])
                w = weapon[i]
                thrown = False
                rng_ok = False
                dmg = 0.0
                cdw = WT[w, WT_CD]
                if a == 7 and w == 2 and WT[2, WT_RANGE] < d <= WT[2, WT_TRANGE]:
                    dmg = WT[2, WT_TDMG]
                    thrown = True
                    rng_ok = True
                elif w == 4:
                    if WT[4, WT_MIN] <= d <= WT[4, WT_RANGE] and arrows[i] > 0:
                        dmg = WT[4, WT_DMG]
                        arrows[i] -= 1
                        rng_ok = True
                    elif d <= WT[0, WT_RANGE]:
                        dmg = WT[0, WT_DMG]
                        cdw = WT[0, WT_CD]
                        rng_ok = True
                else:
                    if d <= WT[w, WT_RANGE]:
                        dmg = WT[w, WT_DMG]
                        rng_ok = True
                if not rng_ok:
                    continue
                cool[i] = cdw
                tox, toy = (pos[j, 0] - pos[i, 0]) / max(d, 1e-6), (pos[j, 1] - pos[i, 1]) / max(d, 1e-6)
                fx[i], fy[i] = tox, toy
                mult = 1.0
                flags = 0
                if asleep[j]:
                    guarded = False
                    for k in range(N):
                        if k != i and k != j and alive[k] and not asleep[k] and ally[j, k] and \
                                _hyp(pos[k, 0] - pos[j, 0], pos[k, 1] - pos[j, 1]) <= P[P_GUARD_R]:
                            guarded = True
                            break
                    if guarded:
                        flags |= 16
                    else:
                        mult *= P[P_AMB_SLEEP]
                        flags |= 1
                    asleep[j] = False
                elif channel[j] >= 0:
                    mult *= P[P_AMB_TOWER]
                    flags |= 2
                else:
                    front = -(fx[j] * tox + fy[j] * toy)
                    if front < -0.5:
                        mult *= P[P_BACK]
                        flags |= 4
                    elif front > 0.5 and shield[j] and weapon[j] != 3 and weapon[j] != 4:
                        mult *= 1 - P[P_SHIELD_BLOCK]
                        flags |= 8
                if armor[j] == 1:
                    mult *= 1 - P[P_LIGHT_RED]
                elif armor[j] == 2:
                    mult *= 1 - P[P_HEAVY_RED]
                dmg *= mult
                if ally[i, j]:
                    flags |= 32
                    betr[i] += 1
                    ally[i, j] = False
                    ally[j, i] = False
                    trust[j, i] = P[P_VICTIM_TRUST]
                    nwit = 0
                    for k in range(N):
                        if k != i and k != j and alive[k] and not asleep[k] and \
                                _hyp(pos[k, 0] - pos[i, 0], pos[k, 1] - pos[i, 1]) <= P[P_WIT_R]:
                            trust[k, i] -= P[P_WIT_DROP]
                            nwit += 1
                    gm_state[3] += 1
                    bf = (1 if flags & 1 else 0) + (2 if flags & 2 else 0)
                    ne = _log(E, ne, t, EV_BETRAY, i, j, bf, nwit)
                else:
                    trust[j, i] = min(trust[j, i], -0.5)
                if thrown:
                    flags |= 64
                hp[j] -= dmg
                last_hit[j] = t
                last_hit[i] = t
                heal_left[j] = 0.0
                busy[j] = 0.0
                channel[j] = -1
                ne = _log(E, ne, t, EV_HIT, i, j, dmg, flags)
                if flags & 2:
                    GS[7] += 1
                if thrown:
                    weapon[i] = 0
                    if ng < MAXG:
                        gt[ng], gx[ng], gy[ng], gin[ng] = IT_SPEAR, pos[j, 0], pos[j, 1], -1
                        ng += 1
                if hp[j] <= 0 and alive[j]:
                    kills[i] += 1
                    place[j] = n_alive
                    alive[j] = False
                    n_alive -= 1
                    elim_t[j] = t
                    asleep[j] = False
                    for k in range(N):
                        ally[j, k] = False
                        ally[k, j] = False
                    ne = _log(E, ne, t, EV_ELIM, j, i, 0, place[j])
                    ng = _drop_all(j, pos, weapon, armor, shield, toolkit, medkits, food_s, water_s, gt, gx, gy,
                                   gin, ng)
            elif a == 3:
                channel[i] = -1
                k = act_tgt[i]
                if k < 0 or gt[k] < 0:
                    continue
                if _hyp(gx[k] - pos[i, 0], gy[k] - pos[i, 1]) > 1.2:
                    continue
                if busy[i] <= 0 and busy_item[i] != k:
                    busy[i] = P[P_PICKUP_T]
                    busy_item[i] = k
                    continue
                if busy[i] > 0:
                    continue
                busy_item[i] = -1
                act[i] = 0
                typ = gt[k]
                inner = gin[k]
                gt[k] = -1
                if t < cd + 30 and gdepot[k] and start_item[i] < 0:
                    start_item[i] = typ
                ne = _log(E, ne, t, EV_PICKUP, i, -1, typ, 0)
                ng = _equip(i, typ, P, WT, weapon, arrows, armor, shield, food_s, water_s, medkits, toolkit,
                            pos, gt, gx, gy, gin, ng)
                if typ == IT_CRATE and inner >= 0:
                    ng = _equip(i, inner, P, WT, weapon, arrows, armor, shield, food_s, water_s, medkits, toolkit,
                                pos, gt, gx, gy, gin, ng)
            elif a == 4:
                act[i] = 0
                if fatigue[i] < 30:          # chua buon ngu thi khong ngu duoc
                    continue
                asleep[i] = True
                channel[i] = -1
                ne = _log(E, ne, t, EV_SLEEP, i, -1, 0, 0)
            elif a == 5:
                k = act_tgt[i]
                if 0 <= k < NT and tup[k] and t >= P[P_UNLOCK] and \
                        _hyp(pos[i, 0] - tower_pos[k, 0], pos[i, 1] - tower_pos[k, 1]) <= P[P_WORK_R]:
                    if channel[i] != k and t - last_chan_log[i] > 10:
                        ne = _log(E, ne, t, EV_CHAN, i, -1, k, 0)
                        last_chan_log[i] = t
                    channel[i] = k
                    chan_time[i] += dt
                else:
                    channel[i] = -1
            elif a == 6:
                act[i] = 0
                channel[i] = -1
                j = act_tgt[i]
                if j < 0 or not alive[j] or ally[i, j] or \
                        _hyp(pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1]) > 8:
                    continue
                ni = 0
                nj = 0
                for q in range(N):
                    if ally[i, q]:
                        ni += 1
                    if ally[j, q]:
                        nj += 1
                if trust[j, i] >= max(genomes[j][GENE_ACCEPT], P[P_ACCEPT_FLOOR]) and not asleep[j] and \
                        ni < P[P_MAX_ALLIES] and nj < P[P_MAX_ALLIES]:
                    ally[i, j] = True
                    ally[j, i] = True
                    trust[i, j] = max(trust[i, j], 0.3)
                    trust[j, i] = max(trust[j, i], 0.3)
                    ne = _log(E, ne, t, EV_ALLY, i, j, 0, 0)
                else:
                    ne = _log(E, ne, t, EV_REFUSE, i, j, 0, 0)
            else:
                channel[i] = -1

        # ===================================== thap
        for k in range(NT):
            if not tup[k]:
                continue
            nwk, tool = _tower_team(k, N, alive, channel, toolkit, ally, P[P_TOWER_ALLIED] > 0.5)
            if nwk >= P[P_WORK_N]:
                sp_ = min(P[P_TEAM_SPEEDUP], nwk / P[P_WORK_N])
                tprog[k] += dt * sp_ / (P[P_CHAN_T] * (P[P_TOOL_MULT] if tool else 1.0))
                if tprog[k] >= 1.0:
                    tup[k] = False
                    tprog[k] = 0.0
                    trep[k] = t + P[P_REPAIR_CD]
                    for i in range(N):
                        if channel[i] == k:
                            channel[i] = -1
                            if alive[i]:
                                tdowns[i] += 1
                    ne = _log(E, ne, t, EV_TDOWN, k, -1, nwk, 0)
            else:
                tprog[k] = max(0.0, tprog[k] - P[P_TOW_DECAY] * dt)
        anyup = False
        for k in range(NT):
            if tup[k]:
                anyup = True
        if not anyup:
            over = True
            outcome = 2
            for i in range(N):
                if alive[i]:
                    place[i] = 1
            ne = _log(E, ne, t, EV_ESCAPE, -1, -1, n_alive, 0)

        # ===================================== quan tro
        if t >= gm_next:
            gm_next = t + P[P_GM_INT]
            if gm_mode == 1:
                ng, ne = _gm_neural(t, night, daylen, P, N, NT, alive, pos, channel, toolkit, ally, tup, tprog, trep,
                                    tower_pos, zcx, zcy, zr, n_alive, hz, gt, gx, gy, gin, ng, E, ne, gm_genome,
                                    gm_state, GS)
            else:
                if np.random.random() < P[P_DROP_P] and ng < MAXG:
                    ang = np.random.uniform(0, 2 * math.pi)
                    rr = math.sqrt(np.random.random()) * zr * 0.9
                    gt[ng] = IT_CRATE
                    gx[ng] = zcx + rr * math.cos(ang)
                    gy[ng] = zcy + rr * math.sin(ang)
                    c = np.random.randint(0, 8)
                    inner_t = -1
                    if c == 0:
                        inner_t = IT_KNIFE
                    elif c == 1:
                        inner_t = IT_SPEAR
                    elif c == 2:
                        inner_t = IT_AXE
                    elif c == 3:
                        inner_t = IT_BOW
                    elif c == 4:
                        inner_t = IT_LIGHT
                    elif c == 5:
                        inner_t = IT_MEDKIT
                    elif c == 6:
                        inner_t = IT_TOOLKIT
                    gin[ng] = inner_t
                    ne = _log(E, ne, t, EV_DROP, -1, -1, inner_t, ng)
                    GS[0] += 1
                    if inner_t == IT_TOOLKIT:
                        GS[9] += 1
                    elif inner_t >= 0 and inner_t <= IT_BOW:
                        GS[8] += 1
                    for k in range(NT):
                        if tup[k] and math.hypot(gx[ng] - tower_pos[k, 0], gy[ng] - tower_pos[k, 1]) < 10.0:
                            GS[1] += 1
                            break
                    ng += 1
                if np.random.random() < P[P_HAZ_P]:
                    ang = np.random.uniform(0, 2 * math.pi)
                    rr = math.sqrt(np.random.random()) * zr * 0.9
                    for h in range(MAXH):
                        if hz[h, 3] <= t:
                            hz[h, 0] = zcx + rr * math.cos(ang)
                            hz[h, 1] = zcy + rr * math.sin(ang)
                            hz[h, 2] = P[P_HAZ_R]
                            hz[h, 3] = t + P[P_HAZ_DUR]
                            ne = _log(E, ne, t, EV_HAZARD, -1, -1, hz[h, 0], hz[h, 1])
                            GS[3] += 1
                            for k in range(NT):
                                if tup[k] and math.hypot(hz[h, 0] - tower_pos[k, 0], hz[h, 1] - tower_pos[k, 1]) < 10.0:
                                    GS[4] += 1
                                    break
                            break
                if np.random.random() < P[P_REP_P]:
                    nd = 0
                    for k in range(NT):
                        if not tup[k] and trep[k] <= t:
                            nd += 1
                    if nd > 0:
                        pick = np.random.randint(0, nd)
                        for k in range(NT):
                            if not tup[k] and trep[k] <= t:
                                if pick == 0:
                                    tup[k] = True
                                    tprog[k] = 0.0
                                    ne = _log(E, ne, t, EV_REPAIR, k, -1, 0, 0)
                                    GS[6] += 1
                                    break
                                pick -= 1


        # ===================================== ket thuc
        if not over:
            if n_alive <= 1:
                over = True
                if n_alive == 1:
                    outcome = 1
                    for i in range(N):
                        if alive[i]:
                            place[i] = 1
                            ne = _log(E, ne, t, EV_WIN, i, -1, 0, 0)
                else:
                    outcome = 4
            elif t >= P[P_MAXT]:
                over = True
                outcome = 3
                # xep hang nguoi con song theo mau
                rank = 1
                done = np.zeros(N, np.bool_)
                for _r in range(n_alive):
                    bi_, bh = -1, -1e9
                    for i in range(N):
                        if alive[i] and not done[i] and hp[i] > bh:
                            bi_, bh = i, hp[i]
                    done[bi_] = True
                    place[bi_] = rank
                    rank += 1
                ne = _log(E, ne, t, EV_TIMEOUT, -1, -1, n_alive, 0)
        t += dt

    stats = np.array([outcome, t, ne])
    return (place, kills, betr, rushed, start_item, chan_time, elim_t, tdowns, stats, GS, E[:min(ne, MAXE)],
            R_pos[:nfr], R_hp[:nfr], R_flag[:nfr], R_ally[:nfr], R_tow[:nfr], R_zone[:nfr], R_haz[:nfr],
            R_gal[:nfr], R_face[:nfr], gt[:ng].copy(), gx[:ng].copy(), gy[:ng].copy(), gin[:ng].copy())



@njit(cache=True)
def _gm_neural(t, night, daylen, P, N, NT, alive, pos, channel, toolkit, ally, tup, tprog, trep, tower_pos,
               zcx, zcy, zr, n_alive, hz, gt, gx, gy, gin, ng, E, ne, g, st, GS):
    """Quan tro mang no-ron. Cung ngan sach voi quan tro ngau nhien: tha do toi da 1 lan/100 s,
    hiem hoa 1 lan/150 s, sua thap 1 lan/200 s (va moi thap van phai cho repair_cd). Khac biet chi o
    cho va luc nao."""
    o = np.zeros(GM_OBS)
    o[0] = t / P[P_MAXT]
    o[1] = (t % daylen) / daylen
    o[2] = 1.0 if night else 0.0
    o[3] = zr / P[P_DOME_R]
    o[4] = n_alive / N
    ntu = 0
    for k in range(NT):
        team, _tl = _tower_team(k, N, alive, channel, toolkit, ally, P[P_TOWER_ALLIED] > 0.5)
        if k < 4:
            o[5 + 4 * k] = 1.0 if tup[k] else 0.0
            o[6 + 4 * k] = tprog[k]
            o[7 + 4 * k] = min(1.0, team / 6.0)
            o[8 + 4 * k] = _hyp(tower_pos[k, 0] - zcx, tower_pos[k, 1] - zcy) / P[P_DOME_R]
        if tup[k]:
            ntu += 1
    nh = 0
    for h in range(MAXH):
        if hz[h, 3] > t:
            nh += 1
    o[21] = nh / MAXH
    o[22] = 1.0 if t >= st[0] else 0.0
    o[23] = 1.0 if t >= st[1] else 0.0
    o[24] = 1.0 if t >= st[2] else 0.0
    o[25] = min(1.0, st[3] / 10.0)
    o[26] = (NT - ntu) / NT
    o[27] = 1.0
    hid = np.zeros(GM_HID)
    for h in range(GM_HID):
        s = g[GM_OBS * GM_HID + h]
        for k in range(GM_OBS):
            s += o[k] * g[k * GM_HID + h]
        hid[h] = math.tanh(s)
    b2 = GM_OBS * GM_HID + GM_HID
    b3 = b2 + GM_HID * GM_OUT
    out = np.zeros(GM_OUT)
    for q in range(GM_OUT):
        s = g[b3 + q]
        for h in range(GM_HID):
            s += hid[h] * g[b2 + h * GM_OUT + q]
        out[q] = s
    choice = np.zeros(4, np.int64)
    off = 0
    for hd in range(4):
        n_ = GM_HEADS[hd]
        best = 0
        for q in range(1, n_):
            if out[off + q] > out[off + best]:
                best = q
        choice[hd] = best
        off += n_
    # nhom dong nhat: nguoi co nhieu nguoi song quanh 10 m nhat
    cl, cln = -1, -1
    for i in range(N):
        if not alive[i]:
            continue
        c = 0
        for j in range(N):
            if j != i and alive[j] and _hyp(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]) < 10:
                c += 1
        if c > cln:
            cl, cln = i, c
    # --- tha tiep te
    if choice[0] > 0 and t >= st[0] and ng < MAXG:
        tg = choice[0]
        x, y = zcx, zcy
        ok = True
        if 1 <= tg <= 4:
            k = tg - 1
            if k < NT:
                x, y = tower_pos[k, 0] + 2.0, tower_pos[k, 1]
                GS[1] += 1
            else:
                ok = False
        elif tg == 5:
            ang = np.random.uniform(0, 2 * math.pi)
            rr = math.sqrt(np.random.random()) * zr * 0.9
            x, y = zcx + rr * math.cos(ang), zcy + rr * math.sin(ang)
        elif tg == 6 and cl >= 0:
            x, y = pos[cl, 0] + 1.5, pos[cl, 1]
            GS[2] += 1
        if ok:
            it = choice[1]
            inner = -1
            if it == 1:
                inner = np.random.randint(0, 3)     # dao / giao / riu
                GS[8] += 1
            elif it == 2:
                inner = IT_TOOLKIT
                GS[9] += 1
            elif it == 3:
                inner = IT_MEDKIT
            gt[ng], gx[ng], gy[ng], gin[ng] = IT_CRATE, x, y, inner
            ne = _log(E, ne, t, EV_DROP, -1, -1, inner, ng)
            ng += 1
            GS[0] += 1
            st[0] = t + P[P_GM_DROP_CD]
    # --- hiem hoa
    if choice[2] > 0 and t >= st[1]:
        tg = choice[2]
        x, y = -1.0, -1.0
        if 1 <= tg <= 4 and tg - 1 < NT:
            x, y = tower_pos[tg - 1, 0], tower_pos[tg - 1, 1]
            GS[4] += 1
        elif tg == 5:
            ang = np.random.uniform(0, 2 * math.pi)
            rr = math.sqrt(np.random.random()) * zr * 0.9
            x, y = zcx + rr * math.cos(ang), zcy + rr * math.sin(ang)
        elif tg == 6 and cl >= 0:
            x, y = pos[cl, 0], pos[cl, 1]
            GS[5] += 1
        if x >= 0:
            for h in range(MAXH):
                if hz[h, 3] <= t:
                    hz[h, 0], hz[h, 1], hz[h, 2], hz[h, 3] = x, y, P[P_HAZ_R], t + P[P_HAZ_DUR]
                    ne = _log(E, ne, t, EV_HAZARD, -1, -1, x, y)
                    GS[3] += 1
                    st[1] = t + P[P_GM_HAZ_CD]
                    break
    # --- sua thap
    if choice[3] > 0 and t >= st[2]:
        k = choice[3] - 1
        if k < NT and not tup[k] and trep[k] <= t:
            tup[k] = True
            tprog[k] = 0.0
            ne = _log(E, ne, t, EV_REPAIR, k, -1, 0, 0)
            GS[6] += 1
            st[2] = t + P[P_GM_REP_CD]
    return ng, ne


@njit(cache=True)
def _tower_team(k, N, alive, channel, toolkit, ally, need_allied):
    """So nguoi tinh cho thap k. Neu need_allied: nhom lon nhat gom mot nguoi dang thao tac
    va cac dong minh cua nguoi do cung dang thao tac (moi nguoi toi da max_allies dong minh)."""
    W = np.empty(N, np.int64)
    nw = 0
    for i in range(N):
        if alive[i] and channel[i] == k:
            W[nw] = i
            nw += 1
    if nw == 0:
        return 0, False
    if not need_allied:
        tool = False
        for a in range(nw):
            if toolkit[W[a]]:
                tool = True
        return nw, tool
    best, best_tool = 0, False
    for a in range(nw):
        size = 1
        tool = toolkit[W[a]]
        for b in range(nw):
            if b != a and ally[W[a], W[b]]:
                size += 1
                if toolkit[W[b]]:
                    tool = True
        if size > best:
            best, best_tool = size, tool
    return best, best_tool


@njit(cache=True)
def _drop_all(i, pos, weapon, armor, shield, toolkit, medkits, food_s, water_s, gt, gx, gy, gin, ng):
    items = np.full(8, -1, np.int64)
    c = 0
    if weapon[i] > 0:
        items[c] = weapon[i] - 1
        c += 1
    if armor[i] == 1:
        items[c] = IT_LIGHT
        c += 1
    elif armor[i] == 2:
        items[c] = IT_HEAVY
        c += 1
    if shield[i]:
        items[c] = IT_SHIELD
        c += 1
    if toolkit[i]:
        items[c] = IT_TOOLKIT
        c += 1
    for _m in range(min(medkits[i], 2)):
        items[c] = IT_MEDKIT
        c += 1
    if food_s[i] + water_s[i] > 0:
        items[c] = IT_BACKPACK
        c += 1
    for n_ in range(c):
        if ng < MAXG:
            gt[ng] = items[n_]
            gx[ng] = pos[i, 0] + 0.4 * math.cos(n_)
            gy[ng] = pos[i, 1] + 0.4 * math.sin(n_)
            gin[ng] = -1
            ng += 1
    weapon[i] = 0
    armor[i] = 0
    shield[i] = False
    toolkit[i] = False
    medkits[i] = 0
    food_s[i] = 0
    water_s[i] = 0
    return ng


@njit(cache=True)
def _equip(i, typ, P, WT, weapon, arrows, armor, shield, food_s, water_s, medkits, toolkit, pos, gt, gx, gy, gin, ng):
    drop = -1
    if typ <= IT_BOW:
        if weapon[i] > 0:
            drop = weapon[i] - 1
        weapon[i] = typ + 1
        if typ == IT_BOW:
            arrows[i] = int(P[P_ARROWS])
    elif typ == IT_LIGHT or typ == IT_HEAVY:
        new = 1 if typ == IT_LIGHT else 2
        if armor[i] > 0 and armor[i] != new:
            drop = IT_LIGHT if armor[i] == 1 else IT_HEAVY
        armor[i] = new
    elif typ == IT_SHIELD:
        shield[i] = True
    elif typ == IT_BACKPACK:
        food_s[i] += int(P[P_BP_FOOD])
        water_s[i] += int(P[P_BP_WATER])
    elif typ == IT_MEDKIT:
        medkits[i] += 1
    elif typ == IT_TOOLKIT:
        toolkit[i] = True
    elif typ == IT_CRATE:
        food_s[i] += 2
        water_s[i] += 2
    if drop >= 0 and ng < MAXG:
        gt[ng], gx[ng], gy[ng], gin[ng] = drop, pos[i, 0] + 0.5, pos[i, 1], -1
        ng += 1
    return ng


# ===================================================== goi tu Python
class FastArena:
    def __init__(self, cfg):
        self.cfg = cfg
        self.P, self.WT, self.ZS = build_params(cfg)
        self._layouts = {}

    def layout(self, seed):
        if seed not in self._layouts:
            if len(self._layouts) > 64:
                self._layouts.clear()
            self._layouts[seed] = build_layout(self.cfg, seed)
        return self._layouts[seed]

    def play(self, genomes, seed, record=False, gm_genome=None):
        L = self.layout(seed)
        r = run_match(self.P, self.WT, self.ZS, L["pos"], L["camp"], L["forests"], L["springs"], L["food_pos"],
                      L["tower_pos"], L["gt"], L["gx"], L["gy"], L["n_ground"], L["fatigue"],
                      np.ascontiguousarray(genomes, dtype=np.float64), seed, record,
                      0 if gm_genome is None else 1,
                      np.zeros(1) if gm_genome is None else np.ascontiguousarray(gm_genome, dtype=np.float64))
        keys = ["place", "kills", "betrayals", "rushed", "start_item", "chan_time", "elim_t", "tdowns", "stats",
                "gm_stats", "events",
                "r_pos", "r_hp", "r_flag", "r_ally", "r_tow", "r_zone", "r_haz", "r_gal", "r_face",
                "g_type", "g_x", "g_y", "g_in"]
        res = dict(zip(keys, r))
        res["outcome"] = ["?", "last_standing", "escape", "timeout", "none_left"][int(res["stats"][0])]
        res["duration"] = float(res["stats"][1])
        res["layout"] = L
        return res
