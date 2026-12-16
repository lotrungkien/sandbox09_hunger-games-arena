"""Xuat va xem lai mot tran cua bo nao da hoc.

  python replay.py export --ckpt runs/phase1/checkpoints/gen_0599.npz --seed 5 --out replay_g599_s5.npz
  python replay.py video  --replay replay_g599_s5.npz --out replay_g599_s5.mp4

Chon 48 bo nao: --pick top (gioi nhat), random (ngau nhien trong quan the).
Video la ban xem 2D de kiem tra hanh vi, khong phai hinh cho video kenh.
"""
import argparse
import math
import subprocess

import numpy as np

from arena.config import load_config
from arena.fast import EV_NAMES, ITEM_NAMES, FastArena

try:
    import cairocffi as cairo
except (ImportError, OSError):
    import cairo

W_PX, H_PX, PANEL = 900, 900, 340
CAMP_COL = [(0.24, 0.90, 0.69), (0.96, 0.65, 0.14), (1.0, 0.48, 0.18), (0.55, 0.62, 0.95), (0.85, 0.4, 0.95),
            (0.95, 0.35, 0.45), (0.5, 0.85, 0.35), (0.35, 0.8, 0.95), (0.95, 0.9, 0.4), (0.75, 0.75, 0.75),
            (0.6, 0.45, 0.3), (0.95, 0.6, 0.8)]
WEAPON_VI = ["tay khong", "dao", "giao", "riu", "cung"]
SHOW = {"betrayal": "PHAN BOI", "alliance": "lien minh", "eliminated": "bi loai", "tower_down": "THAP TAT",
        "gm_repair": "quan tro sua thap", "gm_drop": "tiep te", "gm_hazard": "hiem hoa", "dome_collapse": "MAI VOM SAP",
        "winner": "NGUOI THANG", "gong": "BAT DAU", "zone_shrink": "vung thu hep"}


def export(a):
    cfg = load_config()
    ck = np.load(a.ckpt)
    pop, fit = ck["pop"].astype(np.float64), ck["fit"]
    rng = np.random.default_rng(a.seed)
    if a.pick == "top":
        idx = np.argsort(-fit)[:48]
    else:
        idx = rng.choice(len(pop), 48, replace=False)
    fa = FastArena(cfg)
    gm = None
    if "gm_pop" in ck.files and not a.random_gm:
        gm = ck["gm_pop"][int(np.argmax(ck["gm_fit"]))]
    r = fa.play(pop[idx], a.seed, record=True, gm_genome=gm)
    L = r["layout"]
    np.savez_compressed(a.out, **{k: v for k, v in r.items() if isinstance(v, np.ndarray)},
                        forests=L["forests"], springs=L["springs"], food_pos=L["food_pos"],
                        tower_pos=L["tower_pos"], camp=L["camp"], seed=a.seed, gen=int(ck["gen"]),
                        outcome=r["outcome"], lake=np.array([cfg["map"]["lake"]["x"], cfg["map"]["lake"]["y"],
                                                             cfg["map"]["lake"]["r"]]),
                        size=cfg["map"]["size"], dome_r=cfg["map"]["dome_radius"],
                        countdown=cfg["start"]["countdown"], daylen=cfg["sim"]["day_length"],
                        nightlen=cfg["sim"]["night_length"], unlock=cfg["towers"]["unlock_time"])
    E = r["events"]
    print(a.out, r["outcome"], round(r["duration"]), "s;", len(E), "su kien;",
          "phan boi", int((E[:, 1] == EV_NAMES.index("betrayal")).sum()),
          "thap tat", int((E[:, 1] == EV_NAMES.index("tower_down")).sum()))


def video(a):
    R = np.load(a.replay)
    size = float(R["size"])
    s = W_PX / size
    Pp = lambda x, y: (x * s, y * s)  # noqa: E731
    nfr = R["r_pos"].shape[0]
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
                             "-s", f"{W_PX + PANEL}x{H_PX}", "-r", "20", "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", a.out],
                            stdin=subprocess.PIPE)
    # nen tinh
    bg = cairo.ImageSurface(cairo.FORMAT_ARGB32, W_PX + PANEL, H_PX)
    c = cairo.Context(bg)
    c.set_source_rgb(0.035, 0.07, 0.11)
    c.paint()
    c.arc(*Pp(size / 2, size / 2), float(R["dome_r"]) * s, 0, 2 * math.pi)
    c.set_source_rgb(0.09, 0.15, 0.20)
    c.fill()
    for f in R["forests"]:
        c.arc(*Pp(f[0], f[1]), f[2] * s, 0, 2 * math.pi)
        c.set_source_rgba(0.12, 0.32, 0.20, 0.85)
        c.fill()
    lk = R["lake"]
    c.arc(*Pp(lk[0], lk[1]), lk[2] * s, 0, 2 * math.pi)
    c.set_source_rgb(0.15, 0.38, 0.62)
    c.fill()
    for sp in R["springs"]:
        c.arc(*Pp(sp[0], sp[1]), 4, 0, 2 * math.pi)
        c.set_source_rgb(0.3, 0.6, 0.9)
        c.fill()
    x, y = Pp(size / 2, size / 2)
    c.rectangle(x - 14, y - 14, 28, 28)
    c.set_source_rgba(0.96, 0.65, 0.14, 0.25)
    c.fill()
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W_PX + PANEL, H_PX)
    E = R["events"]
    cd = float(R["countdown"])
    daylen, nightlen, unlock = float(R["daylen"]), float(R["nightlen"]), float(R["unlock"])
    camp = R["camp"]
    gt, gx, gy = R["g_type"], R["g_x"], R["g_y"]
    item_col = {0: (.9, .9, .9), 1: (.9, .9, .9), 2: (.9, .9, .9), 3: (.9, .9, .9), 4: (.4, .7, 1), 5: (.4, .7, 1),
                6: (.4, .7, 1), 7: (.6, .45, .25), 8: (1, .3, .4), 9: (.24, .9, .69), 10: (.96, .65, .14)}
    # nhip quay: 70 s dau 4 khung/giay mo phong (noi suy 1 s), sau do moi 3 s mot khung
    times = [t * 0.25 for t in range(int(70 / 0.25))] + list(np.arange(70, nfr - 1, 3.0))
    times = [t for t in times if t < nfr - 1] + [nfr - 1] * 40
    for tt in times:
        f0 = int(tt)
        f1 = min(f0 + 1, nfr - 1)
        u = tt - f0
        pos = R["r_pos"][f0] * (1 - u) + R["r_pos"][f1] * u
        fl = R["r_flag"][f0]
        cc = cairo.Context(surf)
        cc.set_source_surface(bg)
        cc.paint()
        z = R["r_zone"][f0]
        cc.arc(*Pp(z[0], z[1]), z[2] * s, 0, 2 * math.pi)
        cc.set_source_rgba(1.0, 0.48, 0.18, 0.9)
        cc.set_line_width(2.5)
        cc.stroke()
        for h in R["r_haz"][f0]:
            if h[2] > 0:
                cc.arc(*Pp(h[0], h[1]), h[2] * s, 0, 2 * math.pi)
                cc.set_source_rgba(0.9, 0.2, 0.2, 0.35)
                cc.fill()
        for k, tp in enumerate(R["tower_pos"]):
            x, y = Pp(tp[0], tp[1])
            up, prog = R["r_tow"][f0, k]
            cc.rectangle(x - 8, y - 8, 16, 16)
            if up > 0.5:
                cc.set_source_rgb(0.24, 0.90, 0.69) if f0 >= unlock else cc.set_source_rgb(0.4, 0.55, 0.6)
            else:
                cc.set_source_rgb(0.35, 0.35, 0.38)
            cc.fill()
            if prog > 0:
                cc.arc(x, y, 14, -math.pi / 2, -math.pi / 2 + 2 * math.pi * prog)
                cc.set_source_rgb(0.96, 0.65, 0.14)
                cc.set_line_width(3)
                cc.stroke()
        gal = R["r_gal"][f0]
        for k in range(len(gt)):
            if k < len(gal) and gal[k] and gt[k] >= 0:
                x, y = Pp(gx[k], gy[k])
                cc.rectangle(x - 2.5, y - 2.5, 5, 5)
                cc.set_source_rgb(*item_col[int(gt[k])])
                cc.fill()
        al = np.where(fl & 1)[0]
        A = R["r_ally"][f0]
        cc.set_line_width(1)
        for i in al:
            for j in al:
                if j > i and A[i, j] and np.hypot(*(pos[i] - pos[j])) < 15:
                    cc.move_to(*Pp(*pos[i]))
                    cc.line_to(*Pp(*pos[j]))
                    cc.set_source_rgba(0.24, 0.90, 0.69, 0.4)
                    cc.stroke()
        for i in al:
            x, y = Pp(*pos[i])
            sl = bool(fl[i] & 2)
            col = CAMP_COL[int(camp[i]) % 12]
            r = 4.5 if sl else 6.5
            cc.arc(x, y, r, 0, 2 * math.pi)
            cc.set_source_rgba(*col, 0.45 if sl else 1.0)
            cc.fill()
            if (fl[i] >> 3) & 7:
                cc.arc(x, y, r + 2, 0, 2 * math.pi)
                cc.set_source_rgb(1, 1, 1)
                cc.set_line_width(1.2)
                cc.stroke()
            if fl[i] & 4:
                cc.arc(x, y, r + 5, 0, 2 * math.pi)
                cc.set_source_rgb(0.24, 0.90, 0.69)
                cc.set_line_width(2)
                cc.stroke()
            fc = R["r_face"][f0, i]
            cc.move_to(x, y)
            cc.line_to(x + fc[0] * 10, y + fc[1] * 10)
            cc.set_source_rgba(1, 1, 1, 0.6)
            cc.set_line_width(1)
            cc.stroke()
            cc.rectangle(x - 7, y - 12, 14 * max(0.0, float(R["r_hp"][f0, i])) / 100, 2.5)
            cc.set_source_rgb(0.9, 0.3, 0.3)
            cc.fill()
        if (tt % daylen) >= daylen - nightlen:
            cc.rectangle(0, 0, W_PX, H_PX)
            cc.set_source_rgba(0, 0, 0.08, 0.35)
            cc.fill()
        # bang ben phai
        x0 = W_PX + 16
        cc.rectangle(W_PX, 0, PANEL, H_PX)
        cc.set_source_rgb(0.05, 0.09, 0.14)
        cc.fill()
        cc.select_font_face("monospace")
        cc.set_source_rgb(0.92, 0.95, 0.97)
        cc.set_font_size(18)
        night = (tt % daylen) >= daylen - nightlen
        txt = f"DEM NGUOC {max(0, cd - tt):.0f}" if tt < cd else \
            f"NGAY {int(tt // daylen) + 1} {'DEM' if night else 'NGAY'} t={tt:5.0f}s"
        cc.move_to(x0, 34)
        cc.show_text(txt)
        cc.move_to(x0, 64)
        cc.show_text(f"CON SONG {len(al):2d}/48")
        cc.move_to(x0, 94)
        cc.show_text("THAP " + "".join("#" if u_ > 0.5 else "." for u_ in R["r_tow"][f0, :, 0]))
        cc.set_font_size(13)
        cc.set_source_rgb(0.7, 0.75, 0.8)
        cc.move_to(x0, 122)
        cc.show_text(f"the he {int(R['gen'])}  seed {int(R['seed'])}")
        cc.move_to(x0, 150)
        cc.show_text("SU KIEN GAN DAY")
        y = 170
        past = E[E[:, 0] <= tt]
        shown = [e for e in past if EV_NAMES[int(e[1])] in SHOW][-36:]
        for e in reversed(shown):
            name = EV_NAMES[int(e[1])]
            who = ""
            if name in ("betrayal", "alliance", "eliminated", "channel_start", "winner"):
                who = f" {int(e[2])}" + (f">{int(e[3])}" if e[3] >= 0 else "")
            if name == "gm_drop":
                who = f" ({ITEM_NAMES[int(e[4])] if e[4] >= 0 else 'thuc an'})"
            cc.set_source_rgb(*((1, .45, .45) if name in ("betrayal", "eliminated") else (.85, .88, .9)))
            cc.move_to(x0, y)
            cc.show_text(f"{e[0]:6.0f} {SHOW[name]}{who}")
            y += 17
            if y > H_PX - 10:
                break
        proc.stdin.write(bytes(surf.get_data()))
    proc.stdin.close()
    proc.wait()
    print(a.out, len(times), "khung")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--pick", default="top", choices=["top", "random"])
    e.add_argument("--out", default="replay.npz")
    e.add_argument("--random_gm", action="store_true", help="phase 2: dung quan tro ngau nhien thay vi quan tro tot nhat")
    v = sub.add_parser("video")
    v.add_argument("--replay", required=True)
    v.add_argument("--out", default="replay.mp4")
    a = ap.parse_args()
    export(a) if a.cmd == "export" else video(a)


if __name__ == "__main__":
    main()
