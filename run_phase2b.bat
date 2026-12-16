@echo off
REM Phase 2b: luat moi - loi thoat chi mo cho nguoi da gop tay pha thap.
REM Nguoi choi + quan tro cung tien hoa, 3 dieu kien, cung diem xuat phat (gen_0924.npz).
cd /d %~dp0
set GENS=600
python tests\test_fast.py
if errorlevel 1 (
  echo LOI: kiem tra engine that bai, dung lai.
  pause
  exit /b 1
)
for %%M in (random drama stop) do (
  if exist runs\phase2b_%%M\checkpoints\gen_0599.npz (
    echo Da xong %%M, bo qua.
  ) else (
    python phase2.py --gm %%M --contrib --init gen_0924.npz --gens %GENS% --arenas 60 --gm_pop 20 --workers 60 --out runs\phase2b_%%M
  )
)
python analyze2.py runs phase2b_ > runs\tom_tat_phase2b.txt
type runs\tom_tat_phase2b.txt
call make_replays_phase2b.bat
pause
