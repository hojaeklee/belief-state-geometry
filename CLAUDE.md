# belief-state-geometry

Reproducing Shai et al. (NeurIPS 2024). `README.md` has the status, layout and usage; `GLOSSARY.md` has the terms to use in code and docs.

## Two machines

| | Mac | GPU box (`ssh gpu`, RTX 3080 16 GB) |
|---|---|---|
| Path | `~/Desktop/playgrounds/belief-state-geometry` | `~/code/belief-state-geometry` |
| Role | The git clone: edit, commit, push | A mirror without `.git`: runs what the Mac syncs to it |
| Run here | Tests, lint, `scripts/plot_mess3_msp.py` | Training, and anything that reads or writes `runs/` (`scripts/plot_mess3_probe.py`) |

`runs/` is git-ignored and lives only on the box. `train()` falls back to the CPU without an error, so a training script started on the Mac looks normal and crawls: check `uname` (`Darwin` is the Mac) before starting one.

If your session is on the box itself, run the box commands directly, without `ssh gpu`. Make lasting edits on the Mac: the next sync overwrites the mirror.

## Train on the box

Run these from the repo root on the Mac.

1. Sync the code, uncommitted edits included. Keep every `--exclude`: with `--delete`, dropping `/runs` deletes the checkpoints.

   ```sh
   rsync -az --delete --exclude=/.git --exclude=/.venv --exclude=/runs --exclude=__pycache__ --exclude='.*_cache' ./ gpu:code/belief-state-geometry/
   ```

2. Install dependencies and check for the GPU. Go on only if it prints `True`.

   ```sh
   ssh gpu 'cd ~/code/belief-state-geometry && uv sync -q && uv run python -c "import torch; print(torch.cuda.is_available())"'
   ```

3. Train in a detached tmux session, so the run survives a dropped connection. Give each run a new name: `mkdir` fails on a name already in use, because a second run would mix its checkpoints with the first's.

   ```sh
   ssh gpu 'cd ~/code/belief-state-geometry && mkdir runs/NAME && tmux new -d -s NAME "uv run python -u scripts/train_mess3.py --name NAME > runs/NAME/train.log 2>&1"'
   ```

4. Check on it. The run is over when its tmux session is gone; it succeeded if `train.log` ends with the final `step …: val loss …` line.

   ```sh
   ssh gpu 'cd ~/code/belief-state-geometry && tmux ls; tail -n 3 runs/NAME/metrics.csv runs/NAME/train.log; nvidia-smi'
   ```

5. Probe it on the box, then bring the figure back to commit it. This overwrites `figures/mess3_probe.png`, so do it before the next sync.

   ```sh
   ssh gpu 'cd ~/code/belief-state-geometry && uv run python scripts/plot_mess3_probe.py --name NAME'
   rsync -az gpu:code/belief-state-geometry/figures/ figures/
   ```

## Commits and pushes

- Conventional Commits, one commit per conceptual change.
- The repo is public, so ask before pushing. Syncing to the box doesn't need a push.
