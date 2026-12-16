@echo off
REM Video 2D xem nhanh cho tung tran ke chuyen (chi de xem, khong phai video cuoi).
cd /d %~dp0
for %%F in (runs\story_pha\w30\*_s*.npz runs\story_pha\w45\*_s*.npz runs\story_pha\w60\*_s*.npz) do (
  if not exist %%~dpnF.mp4 python replay.py video --replay %%F --out %%~dpnF.mp4
)
echo Xong. Video nam canh file replay trong runs\story_pha.
pause
