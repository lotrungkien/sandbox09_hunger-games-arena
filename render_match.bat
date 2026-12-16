@echo off
REM Quay mot tran bot thanh video 2D. Doi so seed neu muon xem tran khac.
cd /d %~dp0
python render_match.py --seed 2 --out match_seed2.mp4
python render_match.py --seed 203 --mix coop --out match_coop_seed203.mp4
pause
