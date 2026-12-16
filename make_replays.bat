@echo off
REM Xuat 3 tran cua the he cuoi va 1 tran o moi moc bac thang, kem video 2D xem nhanh.
cd /d %~dp0
if not exist runs\phase1_v2\replays mkdir runs\phase1_v2\replays
for %%G in (0299 0599 0899 1199) do (
  if exist runs\phase1_v2\checkpoints\gen_%%G.npz (
    python replay.py export --ckpt runs\phase1_v2\checkpoints\gen_%%G.npz --seed 11 --out runs\phase1_v2\replays\g%%G_s11.npz
    python replay.py video --replay runs\phase1_v2\replays\g%%G_s11.npz --out runs\phase1_v2\replays\g%%G_s11.mp4
  )
)
for %%S in (22 33) do (
  python replay.py export --ckpt runs\phase1_v2\checkpoints\gen_1199.npz --seed %%S --out runs\phase1_v2\replays\g1199_s%%S.npz
  python replay.py video --replay runs\phase1_v2\replays\g1199_s%%S.npz --out runs\phase1_v2\replays\g1199_s%%S.mp4
)
