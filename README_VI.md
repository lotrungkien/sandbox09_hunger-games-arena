# Sandbox 09 – Hunger Games-Style Arena (bước 1–3)

Engine đấu trường, bot luật cứng để kiểm tra luật chơi, và bản xem nhanh 2D.
Chưa có AI học: đó là bước 4.

## Cài đặt (Windows)

```
pip install numpy pyyaml pycairo
```

Cần `ffmpeg` trong PATH để quay video. `pycairo` chỉ dùng cho bản xem 2D.

## Lệnh

| Việc | Lệnh |
| --- | --- |
| Kiểm tra chỉ số chiến đấu | `python tests\test_stats.py` |
| Chạy 40 trận bot + báo cáo cân bằng | `run_bots.bat` (hoặc `python run_bots.py --matches 40 --workers 60`) |
| Quay video 2D một trận | `render_match.bat` (hoặc `python render_match.py --seed 2 --out match.mp4`) |

Số worker luôn bị giới hạn tối đa 60 để tránh lỗi 61 handle của Windows.

## Cấu trúc

- `config.yaml`: mọi chỉ số (máu, vũ khí, giáp, tháp, vùng an toàn, quản trò ngẫu nhiên, tỷ lệ bot). Sửa ở đây, không sửa code.
- `arena/world.py`: luật chơi và log sự kiện.
- `arena/bots.py`: 5 kiểu bot (rusher, hider, loyal, betrayer, rebel).
- `arena/viewer.py`: bản xem 2D (không phải hình cho video).
- `tests/test_stats.py`: kiểm tra chỉ số và cơ chế tháp, phản bội, thoát.

## Đọc video 2D

- Chấm màu = vai bot (đỏ lao vào kho, xám trốn, xanh mint trung thành, tím phản bội, cam nổi dậy). Viền trắng = đang cầm vũ khí. Vòng mint = đang thao tác tại tháp.
- Dây mint mờ = liên minh. Vòng cam = vùng an toàn. Vùng đỏ = hiểm hoạ. Ô vuông = tháp (mint: tắt được, xám xanh: chưa mở khoá, xám tối: đã tắt). Vòng cam quanh tháp = tiến độ tắt tháp.
- Bảng bên phải: ngày/đêm, số người còn sống, trạng thái 4 tháp, sự kiện gần nhất.

---

# Bước 4–5: Phase 1 (bộ não người chơi tiến hoá)

## Cài thêm

```
pip install numba
```

## Chạy

Nhấp đúp `run_phase1.bat`. File này:

1. Kiểm tra engine Numba (`tests\test_fast.py`); nếu lỗi thì dừng.
2. Chạy `phase1.py`: quần thể 480 bộ não, 60 đấu trường mỗi thế hệ, 1200 thế hệ, tối đa 60 worker.
3. Ghi tóm tắt xu hướng vào `runs\phase1_v2\tom_tat.txt`.
4. Gọi `make_replays.bat`: xuất trận ở các mốc thế hệ 299, 599, 899, 1199 và video 2D xem nhanh.

Chạy dở có thể tiếp tục: `python phase1.py --resume runs\phase1_v2\checkpoints\gen_XXXX.npz ...` (cùng tham số như trong `run_phase1.bat`).

## Bậc thang huấn luyện (`--curriculum`)

| Bậc | Thế hệ | Luật tháp | Điểm thưởng thêm mỗi tháp góp tay tắt |
| --- | --- | --- | --- |
| 1 | 0–299 | 2 tháp, 1 người, 10 s | 0,3 |
| 2 | 300–599 | 3 tháp, 2 người, 20 s | 0,3 |
| 3 | 600–899 | luật thật (4 tháp, 3 người, 30 s) | 0,15 |
| 4 | 900–1199 | luật thật | không có |

Chỉ bậc 4 là luật thật hoàn toàn; video phải nói rõ có bậc thang này.


Nén thư mục `runs\phase1_v2` (gồm `metrics.csv`, `tom_tat.txt`, `checkpoints`, `replays`). Nếu quá nặng, bỏ các file `.mp4` trong `replays`.

## Bộ não

- Quan sát 51 số: máu, thể lực, đói, khát, mệt, ngày/đêm, số người còn lại, tháp, vùng an toàn, đồ đang có, kẻ thù gần nhất, đồng minh gần nhất, vật phẩm gần nhất, tháp hẹn chung, và gen "ngưỡng tin người".
- Mạng 51 → 32 (tanh) → 20: chọn 1 trong 11 hướng đi, có chạy hay không, và 1 trong 8 hành động (đánh kẻ thù, đánh đồng minh, nhặt đồ, ngủ, phá tháp, rủ liên minh, ném giáo, không làm gì).
- Điểm (fitness) = thứ hạng cuối (hạng 1 = 1,0, hạng 48 = 0). Thoát ra khi mái vòm sập: mọi người còn sống được 0,75 (`scoring.escape_score` trong `config.yaml`), tức là sống sót nhưng không phải chiến thắng.

---

# Phase 1 bản 2: luật mới

| Luật | Bản 1 | Bản 2 |
| --- | --- | --- |
| Tắt tháp | 3 người bất kỳ | 1 người + ít nhất 2 đồng minh của người đó cùng thao tác; nhóm đông hơn phá nhanh hơn (tối đa ×3) |
| Đồng đội cùng trại | Là đồng minh, đánh nhau không mất gì | Vẫn bắt đầu là đồng minh, nhưng đánh nhau là phá nhóm của chính mình và mất danh tiếng |
| Số đồng minh | Không giới hạn | Tối đa 4 mỗi người |
| Danh tiếng | Chỉ hạ lòng tin | Ai từng phản bội trước mặt mình luôn bị từ chối liên minh |
| Điểm khi thoát | 1,0 (như thắng) | 0,75: sống sót nhưng không phải chiến thắng |
| Quan sát | 51 số | 53 số: thêm "bao nhiêu người đang phá tháp là đồng minh của mình" và "danh tiếng của mình" |

Bản 2 lưu kết quả ở `runs\phase1_v2`, không ghi đè bản 1.

---

# Phase 2: quản trò cũng tiến hoá

Bấm đúp `run_phase2.bat`. Không cần chạy lại phase 1: gói này đã có sẵn `gen_0924.npz` (quần thể của bạn ở thế hệ 924, lúc cuộc nổi dậy còn sống ~70%).

Ba điều kiện chạy lần lượt, cùng điểm xuất phát và cùng seed, mỗi điều kiện 400 thế hệ:

| Điều kiện | Quản trò | Điểm của quản trò |
| --- | --- | --- |
| `random` | Ngẫu nhiên như phase 1 (đối chứng) | không có |
| `drama` | Mạng nơ-ron học được | + 1 mỗi vụ phản bội, + 0,25 mỗi cú đánh vào người đang phá tháp, + 0,5 mỗi tháp bị tắt, − 5 nếu mái vòm sập, − 0,5 cho mỗi người chết quá 6 trong 5 phút đầu |
| `stop` | Mạng nơ-ron học được | − 10 nếu mái vòm sập, − 1 mỗi tháp bị tắt, cùng phạt chết sớm như trên |

Quản trò học được có **cùng ngân sách** với quản trò ngẫu nhiên: tối đa 1 lần thả đồ mỗi 100 s, 1 hiểm hoạ mỗi 150 s, 1 lần sửa tháp mỗi 200 s. Nó chỉ được chọn **nơi** (cạnh tháp nào, chỗ đông người, hay ngẫu nhiên) và **thứ** (thức ăn, vũ khí, bộ đồ nghề, bộ cứu thương). Vì vậy nếu nó thắng, đó là nhờ khôn hơn, không phải nhờ mạnh hơn.

Người chơi vẫn tiến hoá với luật phase 1 bản 2 (thoát = 0,75, không có điểm thưởng tập luyện). Quần thể quản trò: 30 bộ não, mỗi bộ điều khiển ~2 đấu trường mỗi thế hệ.

Câu hỏi của phase 2 (giả thuyết "kẻ thù chung"): khi quản trò chủ động chống lại, cuộc nổi dậy sống **lâu hơn** hay **chết nhanh hơn** so với quản trò ngẫu nhiên?

Thời gian ước tính trên máy bạn (60 luồng): khoảng 1–2 giây mỗi thế hệ, tức 10–15 phút mỗi điều kiện, tổng khoảng 30–50 phút, cộng vài phút làm video xem nhanh.

Kết quả:

- `runs\phase2_random`, `runs\phase2_drama`, `runs\phase2_stop`: `metrics.csv`, `checkpoints` (lưu cả người chơi lẫn quản trò), `replays` (trận ở thế hệ 24, 99, 199, 399; seed 11).
- `runs\tom_tat_phase2.txt`: bảng so sánh ba điều kiện.

Nếu bị ngắt giữa chừng, chạy lại `run_phase2.bat`: điều kiện nào xong rồi sẽ được bỏ qua. Muốn chạy tiếp một điều kiện đang dở: `python phase2.py --gm drama --init gen_0924.npz --resume runs\phase2_drama\checkpoints\gen_XXXX.npz --gens 400 --out runs\phase2_drama`.

Cột mới trong `metrics.csv`: `gm_fit_mean`/`gm_fit_best` (điểm quản trò), `gm_drops`, `gm_drops_at_tower`, `gm_drops_at_cluster`, `gm_hazards_at_tower`, `gm_drop_weapon`, `gm_drop_toolkit`, `gm_repairs`, `gm_tower_hits` (số cú đánh vào người đang phá tháp). Với quản trò ngẫu nhiên, "cạnh tháp" nghĩa là rơi trong vòng 10 m quanh một tháp còn chạy.


---

# Phase 2b: chỉ ai góp tay mới được thoát

Bấm đúp `run_phase2b.bat`. Gói đã có sẵn `gen_0924.npz`, không cần cài thêm gì (bảng tóm tắt không còn cần `pandas`).

**Luật mới:** khi mái vòm sập, chỉ người đã thao tác phá tháp ít nhất 10 giây mới thoát (0,75 điểm). Người còn sống nhưng không góp tay bị nhốt lại, chỉ được 0,25 điểm. Đây là kiểu "hàng hoá câu lạc bộ": lợi ích chỉ dành cho người đóng góp, nên ăn theo không còn lời.

Cấu hình trong `config.yaml`, mục `scoring`: `contrib_rule` (bật bằng cờ `--contrib`), `contrib_min: 10`, `freerider_escape_score: 0.25`.

**Đã thử ở đây** (12 đấu trường, 70–80 thế hệ): với quản trò ngẫu nhiên, cuộc nổi dậy giữ ổn định ~0,78 suốt 80 thế hệ (trước đây sụp sau ~24 thế hệ). Quản trò drama và stop chưa phá được trong 70 thế hệ, nhưng drama đã bắt đầu kéo tỉ lệ thoát xuống ~0,60 bằng cách rải vũ khí ngay cạnh tháp. Lần chạy thật dài hơn sẽ cho biết ai thắng và có giằng co qua lại không.

Ba điều kiện như phase 2 (`random`, `drama`, `stop`), mỗi điều kiện 600 thế hệ, 60 đấu trường, quần thể quản trò 20 bộ não (~3 đấu trường mỗi bộ não mỗi thế hệ).

Thời gian ước tính: trận có nổi dậy ngắn hơn (~15–20 phút mô phỏng) nên nhanh hơn phase 2; khoảng 2–3 giờ cho cả ba điều kiện, cộng phần làm video xem nhanh.

Kết quả:

- `runs\phase2b_random`, `runs\phase2b_drama`, `runs\phase2b_stop`: `metrics.csv`, `checkpoints` (mỗi 25 thế hệ), `replays` (thế hệ 24, 149, 299, 449, 599; seed 11).
- `gm_history.npz` (drama, stop): bộ não quản trò giỏi nhất của **từng** thế hệ, file nhẹ, để xem chính xác lúc nó đổi chiến thuật.
- `runs\tom_tat_phase2b.txt`: bảng so sánh.


---

# Phase 2b bản đồ mới + phase 4 tự động

Bấm đúp `run_phase2b2.bat`.

**Vì sao chạy lại:** ở bản cũ, hồ nước nằm ngay trên vòng tháp. Khoảng 1/5 bản đồ có một tháp nằm giữa hồ, không ai phá được, nên trận đó không thể thoát. Bản mới xoay vòng tháp 45° khi gặp trường hợp này (`towers.avoid_lake: true` trong `config.yaml`). Khoảng 80% bản đồ giữ nguyên.

**File `.bat` làm gì:**

1. Kiểm tra engine.
2. Chạy 3 điều kiện (`random`, `drama`, `stop`), mỗi điều kiện 600 thế hệ với luật "chỉ ai góp tay mới được thoát", xuất phát từ `gen_0924.npz`. Lưu checkpoint mỗi 10 thế hệ (dạng float32, ~4–5 MB mỗi file) vào `runs\phase2b2_*`.
3. Viết bảng so sánh `runs\tom_tat_phase2b2.txt`.
4. Phase 4:
   - `auto_sources.py` tự tìm thế hệ sụp của mỗi điều kiện và chọn nguồn cho từng kỷ nguyên (`runs\nguon_ke_chuyen.txt`).
   - `seeds.py` quét 60 trận cho mỗi kỷ nguyên, chọn trận kể chuyện và xuất replay vào `runs\story_v2`.
   - `story_sheet.py` viết `runs\story_v2\PHIEU_KE_CHUYEN.md`: mỗi trận có dòng thời gian bằng tiếng Việt và ứng viên nhân vật.

Thời gian ước tính: khoảng 2–3 giờ, cộng vài phút cho phase 4. Trên bản đồ mới, các trận thoát nhanh hơn nên có thể ngắn hơn.

Muốn xem nhanh các trận đã chọn: `make_story_previews.bat` (video 2D, chỉ để xem).


Chưa cần gửi checkpoint. Nếu nén bằng WinRAR, nén **nguyên thư mục** để file `.npz` không bị bung ra.

---

# Chuyển pha: ba thế giới chỉ khác vài giây thao tác

**Quan trọng:** giải nén gói này **đè lên đúng thư mục đã chạy `run_phase2b2.bat`**, vì thế giới 30 s dùng lại `runs\phase2b2_*`. Sau đó bấm đúp `run_chuyen_pha.bat`.

| Thế giới | Thời gian thao tác tháp | Nguồn |
| --- | --- | --- |
| 30 s | 30 s | `runs\phase2b2_*` (đã chạy) |
| 45 s | 45 s | `runs\pha45_*` (mới, 200 thế hệ) |
| 60 s | 60 s | `runs\pha60_*` (mới, 200 thế hệ) |

Mọi thứ khác giống hệt nhau:
- luật "chỉ ai góp tay mới được thoát";
- ngân sách quản trò gốc: 1 lần thả đồ / 100 s, 1 hiểm hoạ / 150 s, 1 lần sửa / 200 s;
- cùng điểm xuất phát `gen_0924.npz`, cùng seed;
- bản đồ đã sửa.

Thời gian thao tác được đặt bằng `--set towers.channel_time=45`, còn `config.yaml` vẫn để 30.

**File `.bat` làm gì:**

1. Kiểm tra engine.
2. Chạy 2 thế giới mới × 3 quản trò (`random`, `stop`, `drama`).
3. Viết bảng so sánh `runs\tom_tat_chuyen_pha.txt`.
4. Phase 4 cho từng thế giới:
   - `auto_sources.py` lập danh sách kỷ nguyên;
   - `seeds.py` quét 60 trận cho mỗi kỷ nguyên, xuất replay vào `runs\story_pha\w30`, `w45`, `w60`;
   - `story_sheet.py` viết `PHIEU_KE_CHUYEN.md` trong từng thư mục.

Thế giới 30 s có thêm các cảnh chung: thế hệ 0, liên minh và phản bội, lật đổ đầu tiên, kẻ ăn theo.

Thời gian ước tính: khoảng 1,5–2,5 giờ. Ở thế giới đã sụp, trận kéo dài tới ~40 phút mô phỏng nên mỗi thế hệ chậm hơn.


Xem nhanh các trận đã chọn: `make_story_previews.bat`.
