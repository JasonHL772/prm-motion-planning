import os
from pathlib import Path
import random
import time

RESULTS_DIR = Path("results")
MPL_CONFIG_DIR = Path("/tmp/eureka_mpl_cache")
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from prm_planner import compute_path_length, plan_prm
from shortcutting import shortcut_path

# Parameters
SEED = 4
NUM_SAMPLES = 300
CONNECT_RADIUS = 2.0
SEGMENT_CHECK_STEPS = 30
SHORTCUT_ITERS = 400


def make_test_cases():
    bounds = (0.0, 10.0, 0.0, 10.0)

    case_layouts = [
        {
            "name": "case_1",
            "env": {
                "bounds": bounds,
                "obstacles": [
                    (2.0, 4.0, 0.0, 6.5),
                    (6.0, 8.0, 3.5, 10.0),
                    (4.4, 5.6, 4.0, 6.0),
                ],
            },
            "start": (0.8, 1.0),
            "goal": (9.2, 9.0),
        },
        {
            "name": "case_2",
            "env": {
                "bounds": bounds,
                "obstacles": [
                    (1.5, 3.3, 1.5, 8.5),
                    (4.5, 6.3, 0.0, 6.0),
                    (7.2, 8.8, 3.0, 10.0),
                ],
            },
            "start": (0.8, 9.0),
            "goal": (9.0, 0.8),
        },
        {
            "name": "case_3",
            "env": {
                "bounds": bounds,
                "obstacles": [
                    (2.0, 8.0, 2.0, 3.0),
                    (2.0, 3.0, 3.0, 7.0),
                    (4.0, 8.0, 7.0, 8.0),
                    (7.0, 8.0, 3.0, 7.0),
                ],
            },
            "start": (1.0, 1.0),
            "goal": (9.0, 9.0),
        },
    ]

    cases = []
    for i, case in enumerate(case_layouts):
        updated_case = dict(case)
        updated_case["seed"] = SEED + i
        cases.append(updated_case)

    return cases


def draw_environment(ax, env):
    xmin, xmax, ymin, ymax = env["bounds"]
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    for obstacle in env["obstacles"]:
        oxmin, oxmax, oymin, oymax = obstacle
        patch = Rectangle(
            (oxmin, oymin),
            oxmax - oxmin,
            oymax - oymin,
            facecolor="#666666",
            edgecolor="black",
            linewidth=1.0,
        )
        ax.add_patch(patch)


def plot_roadmap(env, points, roadmap, sampled_node_count, start, goal, path, save_path):
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_environment(ax, env)

    for node, neighbors in roadmap.items():
        for neighbor, _ in neighbors:
            if neighbor <= node:
                continue

            x_values = [points[node][0], points[neighbor][0]]
            y_values = [points[node][1], points[neighbor][1]]
            ax.plot(x_values, y_values, color="#bdbdbd", linewidth=0.5, zorder=1)

    sample_points = points[:sampled_node_count]
    if sample_points:
        xs = [point[0] for point in sample_points]
        ys = [point[1] for point in sample_points]
        ax.scatter(xs, ys, s=10, color="#1f77b4", alpha=0.8, zorder=2)

    if path is not None:
        path_x = [point[0] for point in path]
        path_y = [point[1] for point in path]
        ax.plot(path_x, path_y, color="#d62728", linewidth=2.5, zorder=4)

    ax.scatter(start[0], start[1], s=90, color="#2ca02c", edgecolor="black", zorder=5)
    ax.scatter(goal[0], goal[1], s=90, color="#ff7f0e", edgecolor="black", zorder=5)
    ax.set_title("PRM Roadmap and Path")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_path_comparison(env, start, goal, original_path, shortcut_path_pts, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    original_length = compute_path_length(original_path)
    shortcut_length = compute_path_length(shortcut_path_pts)

    for ax in axes:
        draw_environment(ax, env)
        ax.scatter(start[0], start[1], s=90, color="#2ca02c", edgecolor="black", zorder=5)
        ax.scatter(goal[0], goal[1], s=90, color="#ff7f0e", edgecolor="black", zorder=5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    original_x = [point[0] for point in original_path]
    original_y = [point[1] for point in original_path]
    axes[0].plot(original_x, original_y, color="#1f77b4", linewidth=2.5)
    axes[0].set_title(f"Original Path\nLength = {original_length:.2f}")

    shortcut_x = [point[0] for point in shortcut_path_pts]
    shortcut_y = [point[1] for point in shortcut_path_pts]
    axes[1].plot(shortcut_x, shortcut_y, color="#d62728", linewidth=2.5)
    axes[1].set_title(f"Shortcut Path\nLength = {shortcut_length:.2f}")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def run_case(case):
    env = case["env"]
    start = case["start"]
    goal = case["goal"]
    seed = case["seed"]
    rng = np.random.default_rng(seed)

    start_time = time.perf_counter()
    points, roadmap, path, stats = plan_prm(
        env=env,
        start=start,
        goal=goal,
        num_samples=NUM_SAMPLES,
        connection_radius=CONNECT_RADIUS,
        num_checks=SEGMENT_CHECK_STEPS,
        rng=rng,
    )

    shortcut = None
    if path is not None:
        # Shortcut the path
        shortcut = shortcut_path(
            path,
            env,
            num_iters=SHORTCUT_ITERS,
            num_checks=SEGMENT_CHECK_STEPS,
            rng=random.Random(seed + 100),
        )

    runtime = time.perf_counter() - start_time

    print(f"{case['name']}:")
    print(f"  nodes: {stats['sampled_nodes']}")
    print(f"  edges: {stats['roadmap_edges']}")
    print(f"  start connected: {'yes' if stats['start_connected'] else 'no'}")
    print(f"  goal connected: {'yes' if stats['goal_connected'] else 'no'}")

    if path is None:
        print("  path found: no")
        print("  shortcutting: skipped")
        print(f"  runtime: {runtime:.2f} s")
        print()
    else:
        original_length = compute_path_length(path)
        shortcut_length = compute_path_length(shortcut)

        print("  path found: yes")
        print(f"  original length: {original_length:.2f}")
        print(f"  shortcut length: {shortcut_length:.2f}")
        print(f"  runtime: {runtime:.2f} s")
        print()

    # Plot results
    plot_roadmap(
        env,
        points,
        roadmap,
        stats["sampled_nodes"],
        start,
        goal,
        path,
        RESULTS_DIR / f"{case['name']}_roadmap.png",
    )

    if shortcut is not None:
        plot_path_comparison(
            env,
            start,
            goal,
            path,
            shortcut,
            RESULTS_DIR / f"{case['name']}_shortcut_comparison.png",
        )


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # Run test cases
    for case in make_test_cases():
        run_case(case)


if __name__ == "__main__":
    main()
