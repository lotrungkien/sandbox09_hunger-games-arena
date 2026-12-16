@echo off
REM Huong 1: ke dung diem chuyen pha. Them hai the gioi 45 s va 60 s (the gioi 30 s = phase2b2 da chay).
REM Tu mo lai trong cua so cmd /k de cua so KHONG tu dong, moi loi deu hien ra.
if "%~1"=="_run" goto main
cmd /k ""%~f0" _run"
exit /b
:main
cd /d "%~dp0"
echo Thu muc: %CD%
python --version
if errorlevel 1 (
  echo LOI: khong tim thay python trong PATH.
  goto :eof
)
python tests\test_fast.py
if errorlevel 1 (
  echo LOI: kiem tra engine that bai, dung lai.
  goto :eof
)
if not exist runs\phase2b2_stop\checkpoints\gen_0599.npz (
  echo CANH BAO: khong thay runs\phase2b2_stop. Hay chep file nay vao dung thu muc da chay run_phase2b2.bat.
  echo The gioi 30 s se bi bo qua trong buoc chon tran.
)
for %%W in (45 60) do (
  for %%M in (random stop drama) do (
    if exist runs\pha%%W_%%M\checkpoints\gen_0199.npz (
      echo Da xong the gioi %%W s, %%M - bo qua.
    ) else (
      python phase2.py --gm %%M --contrib --init gen_0924.npz --gens 200 --arenas 60 --gm_pop 20 --workers 60 --ckpt_every 10 --set towers.channel_time=%%W --out runs\pha%%W_%%M
    )
  )
)
python analyze_pha.py runs > runs\tom_tat_chuyen_pha.txt
type runs\tom_tat_chuyen_pha.txt
REM ---- phase 4: chon tran ke chuyen cho tung the gioi
python auto_sources.py runs phase2b2_ 30 sources_w30.json --base > runs\nguon_ke_chuyen_pha.txt
python auto_sources.py runs pha45_ 45 sources_w45.json >> runs\nguon_ke_chuyen_pha.txt
python auto_sources.py runs pha60_ 60 sources_w60.json >> runs\nguon_ke_chuyen_pha.txt
type runs\nguon_ke_chuyen_pha.txt
for %%W in (30 45 60) do (
  python seeds.py --sources sources_w%%W.json --seeds 60 --workers 60 --out runs\story_pha\w%%W
  python story_sheet.py runs\story_pha\w%%W > runs\story_pha\w%%W\PHIEU_KE_CHUYEN.md
)
echo.
