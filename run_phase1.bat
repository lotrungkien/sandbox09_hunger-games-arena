@echo off
REM ==== Sandbox 09 - Phase 1: tien hoa bo nao nguoi choi, quan tro ngau nhien ====
REM Cai dat lan dau:  pip install numpy pyyaml numba pycairo
REM Toi da 60 worker (gioi han 61 handle cua Windows).
cd /d %~dp0
python tests\test_fast.py
if errorlevel 1 (
  echo LOI: kiem tra engine that bai, dung lai.
  pause
  exit /b 1
)
python phase1.py --gens 1200 --pop 480 --arenas 60 --workers 60 --curriculum --curriculum_gens 300 600 900 --out runs\phase1_v2
python analyze.py runs\phase1_v2 50 > runs\phase1_v2\tom_tat.txt
call make_replays.bat
pause
