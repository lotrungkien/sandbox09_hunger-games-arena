@echo off
REM Moi dieu kien: 1 tran o the he 24, 99, 199, 399 (cung seed 11 de so sanh), kem video 2D xem nhanh.
cd /d %~dp0
for %%M in (random drama stop) do (
  if not exist runs\phase2_%%M\replays mkdir runs\phase2_%%M\replays
  for %%G in (0024 0099 0199 0399) do (
    if exist runs\phase2_%%M\checkpoints\gen_%%G.npz (
      python replay.py export --ckpt runs\phase2_%%M\checkpoints\gen_%%G.npz --seed 11 --out runs\phase2_%%M\replays\g%%G_s11.npz
      python replay.py video --replay runs\phase2_%%M\replays\g%%G_s11.npz --out runs\phase2_%%M\replays\g%%G_s11.mp4
    )
  )
)
