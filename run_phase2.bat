@echo off
REM Phase 2: nguoi choi + quan tro cung tien hoa. Ba dieu kien chay lan luot, cung diem xuat phat (gen_0924.npz).
cd /d %~dp0
set GENS=400
python tests\test_fast.py
if errorlevel 1 (
  echo LOI: kiem tra engine that bai, dung lai.
  pause
  exit /b 1
)
for %%M in (random drama stop) do (
  if exist runs\phase2_%%M\checkpoints\gen_0399.npz (
    echo Da xong %%M, bo qua.
  ) else (
    python phase2.py --gm %%M --init gen_0924.npz --gens %GENS% --arenas 60 --workers 60 --out runs\phase2_%%M
  )
)
python analyze2.py runs phase2_ > runs\tom_tat_phase2.txt
type runs\tom_tat_phase2.txt
call make_replays_phase2.bat
pause
