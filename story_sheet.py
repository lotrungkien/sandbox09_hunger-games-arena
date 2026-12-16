"""Tao phieu ke chuyen (tieng Viet) cho moi replay da chon: python story_sheet.py story > story/PHIEU_KE_CHUYEN.md"""
import glob
import json
import os
import sys

import numpy as np

from arena.fast import EV_NAMES

EV = {n: i for i, n in enumerate(EV_NAMES)}
OUTCOME = {"escape": "mái vòm sập, người phá tháp thoát ra", "last_standing": "một người sống sót cuối cùng",
           "timeout": "hết giờ (45 phút mô phỏng)", "none_left": "không ai sống sót"}
CAUSE = {1: "vùng an toàn", 2: "hiểm hoạ", 3: "đói/khát"}


def mmss(t):
    t = max(0, int(round(t)))
    return f"{t // 60:02d}:{t % 60:02d}"


def where(x, y, towers):
    d = np.hypot(towers[:, 0] - x, towers[:, 1] - y)
    k = int(np.argmin(d))
    return f"tháp {k + 1}" if d[k] < 10 else f"chỗ khác ({x:.0f}, {y:.0f})"


def sheet(path, rep):
    R = np.load(path, allow_pickle=True)
    meta = json.loads(str(R["meta"]))
    E = R["events"]
    k = E[:, 1].astype(int)
    T = R["tower_pos"]
    n = len(R["place"])
    cd = float(R["countdown"])
    w = R["chan_time"] > 5
    out = [f"### {meta['era']} · seed {meta['seed_pick']}: {meta['title']}", ""]
    era = next((e for e in rep if e["era"] == meta["era"]), None)
    if era:
        share = ", ".join(f"{OUTCOME.get(o, o)} {v:.0%}" for o, v in sorted(era["outcome_share"].items(),
                                                                          key=lambda x: -x[1]))
        out.append(f"- Batch {era['n']} trận cùng điều kiện: {share}.")
    out.append(f"- Kết cục trận này: **{OUTCOME.get(str(R['outcome']), R['outcome'])}**, "
               f"dài {mmss(float(E[:, 0].max()) - cd)}.")
    out.append(f"- {int(w.sum())}/{n} người từng phá tháp; {int((k == EV['alliance']).sum())} liên minh; "
               f"{int((k == EV['betrayal']).sum())} vụ phản bội "
               f"({len({(int(x[2]), int(x[3])) for x in E[k == EV['betrayal']]})} cặp khác nhau); {int((k == EV['eliminated']).sum())} người bị loại.")
    out.append(f"- Nguồn: người chơi `{os.path.basename(meta['players'])}`, quản trò "
               f"`{meta['gm'] or 'ngẫu nhiên'}`, arena seed {meta['arena_seed']}, "
               f"thời gian thao tác tháp {meta.get('set', {}).get('towers.channel_time', 30)} s.")
    out += ["", "| Thời điểm (sau tiếng chiêng) | Sự kiện |", "| --- | --- |"]
    bet_shown = 0
    seen = set()
    pairs, plast = {}, {}
    for e in E[k == EV["betrayal"]]:
        key = (int(e[2]), int(e[3]))
        pairs[key] = pairs.get(key, 0) + 1
        plast[key] = e[0] - cd
    for e in E:
        t, kind = e[0] - cd, EV_NAMES[int(e[1])]
        a, b, v1, v2 = int(e[2]), int(e[3]), e[4], e[5]
        line = None
        if kind == "tower_down":
            line = f"**Tháp {a + 1} tắt** ({int(v1)} người cùng thao tác)"
        elif kind == "gm_repair":
            line = f"Quản trò **sửa lại tháp {a + 1}**"
        elif kind == "gm_hazard":
            line = f"Hiểm hoạ ở {where(v1, v2, T)}"
        elif kind == "zone_shrink":
            line = f"Vùng an toàn thu còn bán kính {v1:.0f} m"
        elif kind == "dome_collapse":
            line = "**Mái vòm sập**"
        elif kind == "betrayal":
            fl = int(v1)
            key = (a, b)
            if key in seen and not fl & 3:
                continue
            seen.add(key)
            if bet_shown >= 8:
                continue
            how = " lúc nạn nhân đang ngủ" if fl & 1 else (" lúc nạn nhân đang phá tháp" if fl & 2 else "")
            c = pairs[key]
            extra = (f" (lặp {c} lần đến {mmss(plast[key])}: nạn nhân liên minh lại với chính kẻ vừa đánh mình)"
                     if c > 1 else "")
            line = f"Phản bội: #{a} đánh đồng minh #{b}{how}{extra}"
            bet_shown += 1
        elif kind == "winner":
            line = f"**Người thắng: #{a}**"
        elif kind == "timeout":
            line = "Hết giờ"
        if line and t >= -cd:
            out.append(f"| {mmss(t)} | {line} |")
    el = E[k == EV["eliminated"]]
    if len(el):
        out += ["", "Bị loại theo giai đoạn:", ""]
        for a0, b0 in [(0, 600), (600, 1200), (1200, 1800), (1800, 2800)]:
            s = (el[:, 0] - cd >= a0) & (el[:, 0] - cd < b0)
            if s.any():
                env = el[s & (el[:, 3] < 0)]
                parts = [f"{int((env[:, 4] == c).sum())} vì {CAUSE[c]}" for c in (1, 2, 3) if (env[:, 4] == c).any()]
                parts.append(f"{int((s & (el[:, 3] >= 0)).sum())} bị đánh gục")
                out.append(f"- {mmss(a0)}–{mmss(b0)}: {int(s.sum())} người ({', '.join(parts)})")
    # ung vien nhan vat
    bet = E[k == EV["betrayal"]]
    cand = []
    if len(bet):
        ids, c = np.unique(bet[:, 2].astype(int), return_counts=True)
        j = int(ids[np.argmax(c)])
        cand.append(f"kẻ phản bội nhiều nhất #{j} (trại {int(R['camp'][j]) + 1}, {int(c.max())} vụ)")
    j = int(np.argmax(R["chan_time"]))
    cand.append(f"thợ phá tháp chăm nhất #{j} (trại {int(R['camp'][j]) + 1}, {R['chan_time'][j]:.0f} s thao tác)")
    if (R["rushed"] > 0).any():
        cand.append(f"{int((R['rushed'] > 0).sum())} người lao vào kho lúc mở màn")
    last = np.where(R["place"] == 1)[0]
    if 0 < len(last) <= 3:
        cand.append("người sống sót cuối: " + ", ".join(f"#{i}" for i in last))
    out += ["", "Ứng viên nhân vật: " + "; ".join(cand) + ".", ""]
    return "\n".join(out)


def main():
    try:   # Windows: stdout chuyen huong mac dinh la cp1252, khong ghi duoc tieng Viet
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    d = sys.argv[1] if len(sys.argv) > 1 else "story"
    rep = json.load(open(os.path.join(d, "seeds_report.json"), encoding="utf-8"))
    print("# Phiếu kể chuyện Sandbox 09\n")
    print("Mỗi trận dưới đây được chọn từ batch cùng điều kiện, có kết cục giống đa số (trừ khi ghi khác). "
          "Số người (#) là chỉ số nhân vật trong file replay.\n")
    for p in sorted(glob.glob(os.path.join(d, "*_s*.npz"))):
        print(sheet(p, rep))


if __name__ == "__main__":
    main()
