@echo off
REM Chay 40 tran bot luat cung, toi da 60 worker (gioi han Windows)
cd /d %~dp0
python run_bots.py --matches 40 --workers 60 --out results_bots
pause
