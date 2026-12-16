@echo off
REM Moi dieu kien: 1 tran (seed 11) o the he 24, 149, 299, 449, 599.
cd /d %~dp0
for %%M in (random drama stop) do (
  if not exist runs\phase2b_%%M\replays mkdir runs\phase2b_%%M\replays
  for %%G in (0024 0149 0299 0449 0599) do (
    if exist runs\phase2b_%%M\checkpoints\gen_%%G.npz (
      python replay.py export --ckpt runs\phase2b_%%M\checkpoints\gen_%%G.npz --seed 11 --out runs\phase2b_%%M\replays\g%%G_s11.npz
      python replay.py video --replay runs\phase2b_%%M\replays\g%%G_s11.npz --out runs\phase2b_%%M\replays\g%%G_s11.mp4
    )
  )
)
