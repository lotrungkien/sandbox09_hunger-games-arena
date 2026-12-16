@echo off
REM Phase 2b ban do moi, khong con thap nam trong ho. Tu dong chon tran ke chuyen - phase 4.
REM Tu mo lai trong cua so cmd /k de cua so KHONG tu dong, moi loi deu hien ra.
if "%~1"=="_run" goto main
cmd /k ""%~f0" _run"
exit /b
:main
cd /d "%~dp0"
echo Thu muc: %CD%
where python
python --version
if errorlevel 1 (
  echo LOI: khong tim thay python trong PATH.
  goto :eof
)
set GENS=600
python tests\test_fast.py
if errorlevel 1 (
  echo LOI: kiem tra engine that bai, dung lai.
  goto :eof
)
for %%M in (random drama stop) do (
  if exist runs\phase2b2_%%M\checkpoints\gen_0599.npz (
    echo Da xong %%M, bo qua.
  ) else (
    python phase2.py --gm %%M --contrib --init gen_0924.npz --gens %GENS% --arenas 60 --gm_pop 20 --workers 60 --ckpt_every 10 --out runs\phase2b2_%%M
  )
)
python analyze2.py runs phase2b2_ > runs\tom_tat_phase2b2.txt
type runs\tom_tat_phase2b2.txt
REM ---- phase 4: chon tran ke chuyen
python auto_sources.py runs phase2b2_ > runs\nguon_ke_chuyen.txt
type runs\nguon_ke_chuyen.txt
python seeds.py --sources sources_v2.json --seeds 60 --workers 60 --out runs\story_v2
python story_sheet.py runs\story_v2 > runs\story_v2\PHIEU_KE_CHUYEN.md
echo.
