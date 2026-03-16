# 2D Motion Planning with PRM and Path Shortcutting

Simple 2D motion planning project in a manually defined workspace with rectangular obstacles.

## What it does

- uses PRM to build a roadmap of collision-free points
- uses Dijkstra to find a path from start to goal
- uses path shortcutting to reduce unnecessary turns

## How it works

- the workspace and test cases are defined in `main.py`
- `prm_planner.py` handles sampling, roadmap building, collision checking, and shortest path search
- `shortcutting.py` shortens the PRM path by replacing parts of it with straight collision-free segments

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The main settings are at the top of `main.py`:

- random seed
- number of PRM samples
- connection radius
- collision-check steps
- shortcut iterations

## Output

Running `main.py`:

- prints basic results for 3 test cases
- saves roadmap plots in `results/`
- saves side-by-side before/after shortcut plots in `results/`

Example output files:

- `case_1_roadmap.png`
- `case_1_shortcut_comparison.png`

## Default results

- tested on 3 cases with different random seeds
- path found in all 3
- shortcutting reduced path length in all 3
