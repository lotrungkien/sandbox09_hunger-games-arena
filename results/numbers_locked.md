# numbers_locked.md: Sandbox 09 (bản chuyển pha)

Chỉ những con số dưới đây được dùng trong kịch bản, VO, đồ hoạ và thumbnail. Số mới phải chạy lại và thêm vào đây trước. Số từ các lần chạy có lỗi tháp trong hồ (phase 1, phase 2, phase 2b bản đầu) **không** dùng.

## Thiết lập chung

- 48 người chơi mỗi trận, 12 trại × 4 người, 4 tháp; cần ít nhất 3 người cùng thao tác một tháp; tháp mở khoá sau 5 phút; mái vòm sập khi cả 4 tháp tắt.
- Chỉ ai đã thao tác phá tháp ≥ 10 s mới được thoát (0,75 điểm); người còn sống không góp tay bị nhốt lại (0,25 điểm).
- Ba thế giới chỉ khác thời gian thao tác tháp: 30 s, 45 s, 60 s.
- Quản trò: tối đa 1 lần thả đồ / 100 s, 1 hiểm hoạ / 150 s (bán kính 8 m, 20 s), 1 lần sửa tháp / 200 s; tháp vừa tắt phải chờ 240 s mới sửa được. Quản trò ngẫu nhiên có cùng ngân sách trung bình.
- Xuất phát: quần thể 480 bộ não người chơi (thế hệ 924 của phase 1), 60 đấu trường mỗi thế hệ; quản trò học được: 20 bộ não.
- Bản đồ đã sửa: không tháp nào nằm trong hồ (kiểm 2000 seed).

## Ba thế giới (metrics.csv; "sụp" = trung bình 10 thế hệ < 10% thoát; cột cuối là trung bình 50 thế hệ cuối)

| Thế giới | Quản trò | Thế hệ | Sụp ở | Thoát 10 thế hệ đầu | Thoát | Người phá tháp | Phản bội / trận | Liên minh / trận | Thời lượng trận (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 s | random | 600 | không sụp | 1.00 | 1.00 | 47.7 | 0.3 | 4.1 | 477 |
| 30 s | stop | 600 | không sụp | 0.99 | 1.00 | 47.7 | 0.5 | 8.8 | 471 |
| 30 s | drama | 600 | không sụp | 0.99 | 1.00 | 47.6 | 4.9 | 7.7 | 471 |
| 45 s | random | 200 | không sụp | 0.99 | 1.00 | 47.7 | 0.9 | 9.8 | 511 |
| 45 s | stop | 200 | 131 | 0.95 | 0.00 | 0.5 | 9.6 | 0.8 | 2423 |
| 45 s | drama | 200 | không sụp | 0.96 | 1.00 | 47.6 | 0.4 | 22.0 | 528 |
| 60 s | random | 200 | không sụp | 0.98 | 1.00 | 47.7 | 1.0 | 7.3 | 565 |
| 60 s | stop | 200 | 12 | 0.26 | 0.00 | 0.0 | 26.2 | 6.2 | 2551 |
| 60 s | drama | 200 | 12 | 0.29 | 0.00 | 0.0 | 5.4 | 0.2 | 2520 |

## Thế giới 45 s, quản trò stop

| Thế hệ | Thoát | Người phá tháp | Điểm quản trò tốt nhất | Sửa tháp / trận | Hiểm hoạ vào đám đông / trận | Liên minh / trận | Thời lượng (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0–9 | 0.95 | 45.9 | -10.7 | 0.09 | 2.2 | 17.8 | 591 |
| 10–19 | 1.00 | 46.4 | -13.4 | 0.01 | 3.4 | 17.1 | 521 |
| 20–74 | 1.00 | 47.3 | -13.6 | 0.00 | 3.4 | 17.1 | 517 |
| 80–114 | 0.88 | 46.6 | -8.3 | 0.29 | 4.2 | 15.8 | 685 |
| 115–119 | 0.77 | 44.9 | -7.2 | 0.50 | 5.2 | 6.6 | 926 |
| 120–124 | 0.37 | 42.0 | -3.0 | 0.90 | 9.2 | 4.0 | 1599 |
| 125–129 | 0.00 | 16.2 | -0.4 | 0.53 | 14.8 | 1.0 | 2244 |
| 150–199 | 0.00 | 0.5 | 0.0 | 0.00 | 16.2 | 0.8 | 2423 |

- Chiêu: sửa tháp ngay khi luật cho phép. Trong 12 trận thất bại đã soi (45 s và 60 s), quản trò sửa lần đầu 240–347 s sau khi tháp tắt (9/12 trận trong khoảng 240–270 s).
- Trận seed 21 (thế giới 45 s, người chơi thế hệ 119, quản trò thế hệ 126): tháp 1, 2, 3 tắt lúc 5:21, 6:21, 7:29; quản trò sửa tháp 1 lúc 9:21; tháp 4 tắt lúc 10:37, mái vòm không sập; 28 người chết vì hiểm hoạ trong 10:00–20:00; kết thúc 33:00 với 1 người sống.
- Thế giới 30 s, drama: phản bội 3.7 → 4.9, đánh vào người đang phá tháp 6.5 → 12.3 mỗi trận (50 thế hệ đầu → 50 cuối), thoát vẫn 1,00.

## Phép thử chọn trận (60 trận mỗi dòng, runs\story_pha)

| Kỷ nguyên | Trận | Kết cục | Người phá tháp | Phản bội | Liên minh | Người phá tháp chết vì hiểm hoạ |
| --- | --- | --- | --- | --- | --- | --- |
| c01_chaos | 60 | 1 người sống 100% | 2 | 22.5 | 23 | 0.1 |
| c02_alliance | 60 | thoát 98%, 1 người sống 2% | 45 | 1.9 | 12 | 0.1 |
| c03_overthrow | 60 | thoát 98%, 1 người sống 2% | 45 | 1.9 | 12 | 0.1 |
| c04_freerider | 60 | 1 người sống 85%, hết giờ 15% | 3 | 8.9 | 41 | 1.2 |
| w30_a_start | 60 | thoát 98%, 1 người sống 2% | 45 | 1.9 | 12 | 0.1 |
| w45_a_start | 60 | thoát 95%, 1 người sống 5% | 46 | 2.0 | 13 | 0.4 |
| w45_b_random_end | 60 | thoát 100% | 48 | 0.7 | 8 | 0.0 |
| w45_c_stop_attack | 60 | thoát 52%, 1 người sống 48% | 45 | 0.7 | 7 | 13.0 |
| w45_d_stop_vs_origin | 60 | thoát 63%, 1 người sống 37% | 42 | 8.9 | 24 | 14.8 |
| w45_e_stop_after | 60 | 1 người sống 100% | 0 | 8.5 | 1 | 0.1 |
| w45_c_drama_attack | 60 | 1 người sống 53%, thoát 47% | 42 | 9.2 | 27 | 20.9 |
| w45_d_drama_vs_origin | 60 | thoát 73%, 1 người sống 27% | 43 | 7.5 | 24 | 8.1 |
| w45_e_drama_after | 60 | thoát 100% | 48 | 0.3 | 22 | 0.2 |
| w60_a_start | 60 | thoát 80%, 1 người sống 20% | 47 | 2.1 | 15 | 0.9 |
| w60_b_random_end | 60 | thoát 100% | 48 | 0.2 | 7 | 0.0 |
| w60_c_stop_attack | 60 | 1 người sống 90%, thoát 10% | 41 | 9.3 | 30 | 29.9 |
| w60_d_stop_vs_origin | 60 | 1 người sống 77%, thoát 23% | 43 | 6.5 | 29 | 26.1 |
| w60_e_stop_after | 60 | 1 người sống 58%, hết giờ 42% | 0 | 29.9 | 5 | 0.0 |
| w60_c_drama_attack | 60 | 1 người sống 68%, thoát 32% | 43 | 9.9 | 28 | 26.8 |
| w60_d_drama_vs_origin | 60 | 1 người sống 82%, thoát 18% | 43 | 9.0 | 30 | 24.4 |
| w60_e_drama_after | 60 | 1 người sống 97%, hết giờ 3% | 0 | 11.3 | 0 | 0.0 |

Đọc bảng: `w45_d_drama_vs_origin` = quản trò drama cuối (thế hệ 199) của thế giới 45 s gặp người nổi dậy gốc; `w45_e_drama_after` = cùng quản trò đó gặp người chơi đã cùng tiến hoá.

## Lưu ý khi viết

- "Phản bội" = đánh một người đang là đồng minh, kể cả bạn cùng trại; có thể lặp lại cùng một cặp vì nạn nhân liên minh lại với kẻ vừa đánh mình. Khi nói "bao nhiêu người bị phản bội", dùng số cặp khác nhau trong phiếu kể chuyện.
- Trận thất bại chiếu trong cảnh quản trò ra đòn thuộc nhóm có tỉ lệ ghi ở bảng trên; khi chiếu, nói đúng tỉ lệ.
- Không nói quản trò mạnh hơn một cách tuyệt đối.

## Bổ sung cho kịch bản v2.1 (đã kiểm trên metrics và replay)

| Số liệu | Giá trị | Nguồn |
| --- | --- | --- |
| Warden stop thắng ở thế giới 30 s | 23 / 36.000 trận | `phase2b2_stop/metrics.csv`, tổng (1 − escape) × 60 |
| Warden stop thắng ở thế giới 45 s, thế hệ 20–74 | 7 / 3.300 trận | `pha45_stop/metrics.csv` |
| Juno (#19), trận w45 `c_stop_attack` seed 21 | Thao tác 185 s (cao nhất trận); đứng ở tháp 4 từ 10:10 tới 10:35; tháp 4 tắt 10:37; bị loại vì hiểm hoạ 10:39 | replay |
| Seed 21, sau Juno | 10:00–20:00 có 30 người bị loại (28 hiểm hoạ, 1 vùng an toàn, 1 đói khát), trừ Juno còn 29 | replay |
| Rook (#35), seed 21 | 0 s thao tác; người cuối cùng còn sống, 33:00 | replay |
| Seed 21, đồng hồ sửa tháp | Tháp 1 tắt 5:21, sửa lại 9:21 (đúng 240 s); hiểm hoạ cách tháp 4 khoảng 2 m lúc 10:21 | replay |
| Dex (#30) và Bo (#29), w45 `e_drama_after` seed 37 | Cùng trại; 13 cú đấm tay (5 sát thương), 13 lần liên minh lại (00:01–00:13 và 03:45–03:59); cả hai thoát, mái vòm sập 8:27 | replay |
| w60 `e_stop_after` seed 37 | 0/48 người phá tháp; 23 vụ phản bội, 21 nạn nhân khác nhau, cả 23 trong cùng trại; kết thúc 43:59 | replay |
| Ngày và đêm | Đêm bắt đầu từ phút 6:30 sau tiếng chiêng mỗi chu kỳ 10 phút; các vụ đánh người đang ngủ lúc 00:59 và 03:45 là ban ngày | `arena/fast.py`, config sim |
