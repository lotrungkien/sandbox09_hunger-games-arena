@echo off
REM Tao video 2D cho moi tran co san trong results\ (khong can huan luyen lai). Can ffmpeg trong PATH.
cd /d %~dp0
for /r results %%F in (*.npz) do (
  if /i not "%%~nxF"=="gm_history.npz" if not exist "%%~dpnF.mp4" python replay.py video --replay "%%F" --out "%%~dpnF.mp4"
)
echo Xong. Video nam canh tung file replay trong results\
pause
