"""Ban xem nhanh 2D nhin tu tren xuong (chi de kiem tra luat, khong phai hinh cho video)."""
import math
import subprocess

try:
    import cairocffi as cairo
except (ImportError, OSError):   # Windows: pycairo co san thu vien cairo
    import cairo
import numpy as np

from .world import WEAPONS

W_PX, H_PX, PANEL = 900, 900, 340
ROLE_COL = {"rusher": (1.0, 0.36, 0.26), "hider": (0.55, 0.62, 0.70), "loyal": (0.24, 0.90, 0.69),
            "betrayer": (0.80, 0.40, 0.95), "rebel": (0.96, 0.65, 0.14), "?": (0.9, 0.9, 0.9)}
ITEM_COL = {"knife": (0.9, 0.9, 0.9), "spear": (0.9, 0.9, 0.9), "axe": (0.9, 0.9, 0.9), "bow": (0.9, 0.9, 0.9),
            "light_armor": (0.4, 0.7, 1.0), "heavy_armor": (0.4, 0.7, 1.0), "shield": (0.4, 0.7, 1.0),
            "backpack": (0.6, 0.45, 0.25), "medkit": (1.0, 0.3, 0.4), "toolkit": (0.24, 0.90, 0.69),
            "crate": (0.96, 0.65, 0.14)}
KIND_VI = {"betrayal": "PHAN BOI", "alliance": "lien minh", "eliminated": "bi loai", "tower_down": "THAP TAT",
           "gm_repair": "quan tro sua thap", "gm_drop": "tiep te", "gm_hazard": "hiem hoa",
           "dome_collapse": "MAI VOM SAP", "winner": "NGUOI THANG", "gong": "BAT DAU", "zone_shrink": "vung thu hep"}


class Viewer:
    def __init__(self, world, out_path, fps=20):
        self.w = world
        self.s = W_PX / world.size
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
             "-s", f"{W_PX + PANEL}x{H_PX}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", out_path],
            stdin=subprocess.PIPE)
        self.bg = self._background()
        self.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W_PX + PANEL, H_PX)

    def P(self, p):
        return p[0] * self.s, p[1] * self.s

    def _background(self):
        w = self.w
        bg = cairo.ImageSurface(cairo.FORMAT_ARGB32, W_PX + PANEL, H_PX)
        c = cairo.Context(bg)
        c.set_source_rgb(0.035, 0.07, 0.11)
        c.paint()
        cx, cy = self.P(w.center)
        c.arc(cx, cy, w.dome_r * self.s, 0, 2 * math.pi)
        c.set_source_rgb(0.09, 0.15, 0.20)
        c.fill()
        for f in w.forests:
            x, y = self.P(f[:2])
            c.arc(x, y, f[2] * self.s, 0, 2 * math.pi)
            c.set_source_rgba(0.12, 0.32, 0.20, 0.85)
            c.fill()
        x, y = self.P(w.lake[:2])
        c.arc(x, y, w.lake[2] * self.s, 0, 2 * math.pi)
        c.set_source_rgb(0.15, 0.38, 0.62)
        c.fill()
        for sp in w.springs:
            x, y = self.P(sp)
            c.arc(x, y, 4, 0, 2 * math.pi)
            c.set_source_rgb(0.3, 0.6, 0.9)
            c.fill()
        for p in w.pedestals:
            x, y = self.P(p)
            c.rectangle(x - 3, y - 3, 6, 6)
            c.set_source_rgba(0.6, 0.6, 0.65, 0.5)
            c.fill()
        x, y = self.P(w.center)
        c.rectangle(x - 14, y - 14, 28, 28)
        c.set_source_rgba(0.96, 0.65, 0.14, 0.25)
        c.fill()
        return bg

    def frame(self, w=None):
        w = self.w
        c = cairo.Context(self.surf)
        c.set_source_surface(self.bg)
        c.paint()
        night = w.is_night()
        # thuc an
        for p, a in zip(w.food_pos, w.food_amt):
            if a > 0:
                x, y = self.P(p)
                c.arc(x, y, 2 + a, 0, 2 * math.pi)
                c.set_source_rgba(0.55, 0.85, 0.35, 0.8)
                c.fill()
        # vung an toan
        x, y = self.P(w.zone_c)
        c.arc(x, y, w.zone_r * self.s, 0, 2 * math.pi)
        c.set_source_rgba(1.0, 0.48, 0.18, 0.9)
        c.set_line_width(2.5)
        c.stroke()
        for h in w.hazards:
            x, y = self.P(h[:2])
            c.arc(x, y, h[2] * self.s, 0, 2 * math.pi)
            c.set_source_rgba(0.9, 0.2, 0.2, 0.35)
            c.fill()
        # thap
        for k, tp in enumerate(w.tower_pos):
            x, y = self.P(tp)
            c.rectangle(x - 8, y - 8, 16, 16)
            if w.tower_up[k]:
                c.set_source_rgb(0.24, 0.90, 0.69) if w.t >= w.cfg["towers"]["unlock_time"] else \
                    c.set_source_rgb(0.4, 0.55, 0.6)
            else:
                c.set_source_rgb(0.35, 0.35, 0.38)
            c.fill()
            if w.tower_prog[k] > 0:
                c.arc(x, y, 14, -math.pi / 2, -math.pi / 2 + 2 * math.pi * w.tower_prog[k])
                c.set_source_rgb(0.96, 0.65, 0.14)
                c.set_line_width(3)
                c.stroke()
        # vat pham
        for it in w.ground:
            if it is None:
                continue
            x, y = self.P((it["x"], it["y"]))
            c.rectangle(x - 2.5, y - 2.5, 5, 5)
            c.set_source_rgb(*ITEM_COL.get(it["type"], (1, 1, 1)))
            c.fill()
        # duong lien minh
        al = np.where(w.alive)[0]
        c.set_line_width(1)
        for a in al:
            for b in al:
                if b > a and w.ally[a, b] and w.dist(a, b) < 15:
                    c.move_to(*self.P(w.pos[a]))
                    c.line_to(*self.P(w.pos[b]))
                    c.set_source_rgba(0.24, 0.90, 0.69, 0.35)
                    c.stroke()
        # nguoi choi
        for i in al:
            x, y = self.P(w.pos[i])
            col = ROLE_COL.get(w.roles[i], (1, 1, 1))
            r = 6.5 if not w.asleep[i] else 4.5
            c.arc(x, y, r, 0, 2 * math.pi)
            c.set_source_rgba(*col, 0.45 if w.asleep[i] else 1.0)
            c.fill()
            if w.weapon[i]:
                c.arc(x, y, r + 2, 0, 2 * math.pi)
                c.set_source_rgb(1, 1, 1)
                c.set_line_width(1.2)
                c.stroke()
            if w.channel[i] >= 0:
                c.arc(x, y, r + 5, 0, 2 * math.pi)
                c.set_source_rgb(0.24, 0.90, 0.69)
                c.set_line_width(2)
                c.stroke()
            fx, fy = w.facing[i]
            c.move_to(x, y)
            c.line_to(x + fx * 10, y + fy * 10)
            c.set_source_rgba(1, 1, 1, 0.6)
            c.set_line_width(1)
            c.stroke()
            # thanh mau
            c.rectangle(x - 7, y - 12, 14 * max(0, w.hp[i]) / 100, 2.5)
            c.set_source_rgb(0.9, 0.3, 0.3)
            c.fill()
        if night:
            c.rectangle(0, 0, W_PX, H_PX)
            c.set_source_rgba(0.0, 0.0, 0.08, 0.35)
            c.fill()
        self._panel(c)
        self.proc.stdin.write(bytes(self.surf.get_data()))

    def _panel(self, c):
        w = self.w
        x0 = W_PX + 16
        c.rectangle(W_PX, 0, PANEL, H_PX)
        c.set_source_rgb(0.05, 0.09, 0.14)
        c.fill()
        c.select_font_face("monospace")
        c.set_source_rgb(0.92, 0.95, 0.97)
        c.set_font_size(18)
        y = 34
        cd = w.cfg["start"]["countdown"]
        txt = f"DEM NGUOC {max(0, cd - w.t):.0f}" if w.t < cd else \
            f"NGAY {w.day()}  {'DEM' if w.is_night() else 'NGAY'}  t={w.t:5.0f}s"
        c.move_to(x0, y)
        c.show_text(txt)
        y += 30
        c.move_to(x0, y)
        c.show_text(f"CON SONG {w.alive_count():2d}/48")
        y += 30
        c.move_to(x0, y)
        st = "".join("#" if u else "." for u in w.tower_up)
        c.show_text(f"THAP {st}  seed {w.seed}")
        y += 34
        c.set_font_size(13)
        for role, col in ROLE_COL.items():
            if role == "?":
                continue
            n = sum(1 for i in np.where(w.alive)[0] if w.roles[i] == role)
            c.set_source_rgb(*col)
            c.move_to(x0, y)
            c.show_text(f"{role:9s} {n:2d}")
            y += 18
        y += 14
        c.set_source_rgb(0.7, 0.75, 0.8)
        c.move_to(x0, y)
        c.show_text("SU KIEN GAN DAY")
        y += 20
        shown = [e for e in w.events if e.kind in KIND_VI][-22:]
        for e in reversed(shown):
            t = KIND_VI[e.kind]
            who = ""
            if e.a >= 0:
                who = f" {e.a}"
            if e.b >= 0:
                who += f">{e.b}"
            col = (1.0, 0.45, 0.45) if e.kind in ("betrayal", "eliminated") else (0.85, 0.88, 0.9)
            c.set_source_rgb(*col)
            c.move_to(x0, y)
            c.show_text(f"{e.t:6.0f} {t}{who}")
            y += 17
            if y > H_PX - 10:
                break

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
