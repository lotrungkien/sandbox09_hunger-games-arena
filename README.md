# Sandbox 09 – AI Hunger Games Arena

Source code and raw results behind the @kieen_sandbox video in which AI players evolve inside a Hunger Games-style arena. An AI game master evolves alongside them, either to create drama or to stop a rebellion.

48 players (12 camps × 4) fight, ally, betray, and can try to escape by shutting down 4 towers together. Every brain is a small neural network trained by evolution, with no hand-written strategy.

You can:
- **look at the numbers** behind every claim in the video (`results/`),
- **replay any match from the video in 2D** (no training needed),
- **re-run the whole experiment** on your own PC.

Text inside the code and the 2D viewer is in Vietnamese without diacritics. A Vietnamese guide is in `README_VI.md`.

## Install

```
pip install -r requirements.txt
```

`ffmpeg` must be on your PATH to make the 2D videos.

All `.bat` files are for Windows. On macOS or Linux, run the `python ...` lines inside them directly.

## 1. See the numbers (seconds)

```
show_results.bat
```

The same tables are also in plain text:

| File | What it holds |
| --- | --- |
| `results/numbers_locked.md` | Every number used in the video, with its source |
| `results/phase1_v2/` | Phase 1: 480 player brains, 1200 generations (`metrics.csv`, `args.json`, `tom_tat.txt`) |
| `results/transition/` | 45 s and 60 s worlds × 3 game masters (`random`, `stop`, `drama`): `metrics.csv`, `args.json`, `gm_history.npz`, summary tables |

## 2. Replay matches in 2D (minutes)

```
play_results.bat
```

This makes an `.mp4` next to every replay in `results/`. You can also replay a single match:

```
python replay.py video --replay results/story_pha/w45/w45_c_stop_attack_s21.npz --out match.mp4
```

| Folder | Matches |
| --- | --- |
| `results/story_pha/w30`, `w45`, `w60` | The matches used in the video, one folder per world (30 s / 45 s / 60 s tower-hacking time). `PHIEU_KE_CHUYEN.md` gives each match's timeline. |
| `results/phase1_v2/replays` | Player brains at generations 299, 599, 899, 1199 |

How to read the 2D view:
- Dots are players, coloured by camp.
- Faint lines are alliances.
- The orange ring is the safe zone and red areas are hazards.
- Squares are towers.
- The panel on the right shows the clock, survivors, tower states and recent events.

Export a new match from the starting population (generation 924):

```
python replay.py export --ckpt gen_0924.npz --seed 5 --out my_match.npz
```

## 3. Re-run the experiment (hours)

Run these in order. Each step writes its output to `runs/`.

| Step | Command | Time on a 36-core PC |
| --- | --- | --- |
| Engine tests | `python tests/test_fast.py` and `python tests/test_stats.py` | 1 min |
| Rule-based bots (balance check) | `run_bots.bat` | minutes |
| Phase 1: players evolve (1200 gen) | `run_phase1.bat` | several hours |
| 30 s world × 3 game masters (600 gen) | `run_phase2b2.bat` | 2–3 h |
| 45 s and 60 s worlds × 3 game masters (200 gen) | `run_chuyen_pha.bat` | 1.5–2.5 h |

You can skip Phase 1. `gen_0924.npz` is the Phase 1 population at generation 924, which every later run starts from.

All rules and numbers live in `config.yaml`. A single value can be changed without editing the file, for example `--set towers.channel_time=45`.

Worker count is capped at 60 because of the Windows 61-handle limit.

Every run uses fixed seeds, so the same settings give the same matches. Small differences can still appear across CPUs and library versions.

## Code map

| Path | Role |
| --- | --- |
| `arena/world.py`, `arena/fast.py` | Game rules: readable version and fast Numba version |
| `arena/bots.py` | 5 rule-based bot types used to test the rules |
| `arena/scoring.py` | Player scoring: escape 0.75, contributors-only escape rule |
| `phase1.py` | Evolution of player brains (53 inputs → 32 → 20 outputs) |
| `phase2.py` | Co-evolution with a learning game master |
| `replay.py` | Export a match from a checkpoint, render a 2D video |
| `analyze*.py` | Summary tables from `metrics.csv` |
| `auto_sources.py`, `seeds.py`, `story_sheet.py` | Pick representative matches and write their timelines |

## Notes

- The early Phase 2 / Phase 2b runs had a map bug: a tower could sit inside a lake. Those results are **not** used in the video and are not included. The fixed map is `towers.avoid_lake: true`.
- The 2D view is a debugging tool. The visuals in the video were made separately.
