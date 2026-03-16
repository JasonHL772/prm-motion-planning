import heapq
import math

import numpy as np


def point_in_collision(point, env):
    x, y = point
    xmin, xmax, ymin, ymax = env["bounds"]

    if x < xmin or x > xmax or y < ymin or y > ymax:
        return True

    for obstacle in env["obstacles"]:
        oxmin, oxmax, oymin, oymax = obstacle
        if oxmin <= x <= oxmax and oymin <= y <= oymax:
            return True

    return False


def distance(point_a, point_b):
    dx = point_a[0] - point_b[0]
    dy = point_a[1] - point_b[1]
    return math.hypot(dx, dy)


def sample_free_points(env, num_samples, rng):
    xmin, xmax, ymin, ymax = env["bounds"]
    points = []
    max_tries = num_samples * 200
    tries = 0

    # Sample collision-free nodes
    while len(points) < num_samples and tries < max_tries:
        point = (
            rng.uniform(xmin, xmax),
            rng.uniform(ymin, ymax),
        )

        if not point_in_collision(point, env):
            points.append(point)

        tries += 1

    return points


def is_collision_free_segment(point_a, point_b, env, num_checks=30):
    for t in np.linspace(0.0, 1.0, num_checks):
        x = point_a[0] + t * (point_b[0] - point_a[0])
        y = point_a[1] + t * (point_b[1] - point_a[1])
        if point_in_collision((x, y), env):
            return False

    return True


def add_edge(roadmap, node_a, node_b, weight):
    if not any(neighbor == node_b for neighbor, _ in roadmap[node_a]):
        roadmap[node_a].append((node_b, weight))


def count_edges(roadmap):
    total = 0

    for neighbors in roadmap.values():
        total += len(neighbors)

    return total // 2


def build_roadmap(points, env, connection_radius, num_checks=30):
    roadmap = {i: [] for i in range(len(points))}

    # Connect nearby nodes
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            edge_length = distance(points[i], points[j])
            if edge_length > connection_radius:
                continue

            if is_collision_free_segment(points[i], points[j], env, num_checks):
                add_edge(roadmap, i, j, edge_length)
                add_edge(roadmap, j, i, edge_length)

    return roadmap


def add_start_goal(points, roadmap, start, goal, env, connection_radius, num_checks=30):
    if point_in_collision(start, env) or point_in_collision(goal, env):
        return None, None, None, None, False, False

    all_points = list(points) + [start, goal]
    updated_roadmap = {i: list(roadmap[i]) for i in roadmap}
    start_idx = len(points)
    goal_idx = len(points) + 1
    updated_roadmap[start_idx] = []
    updated_roadmap[goal_idx] = []

    for new_idx in [start_idx, goal_idx]:
        for other_idx in range(len(all_points)):
            if other_idx == new_idx:
                continue

            edge_length = distance(all_points[new_idx], all_points[other_idx])
            if edge_length > connection_radius:
                continue

            if is_collision_free_segment(
                all_points[new_idx], all_points[other_idx], env, num_checks
            ):
                add_edge(updated_roadmap, new_idx, other_idx, edge_length)
                add_edge(updated_roadmap, other_idx, new_idx, edge_length)

    start_connected = len(updated_roadmap[start_idx]) > 0
    goal_connected = len(updated_roadmap[goal_idx]) > 0

    return (
        all_points,
        updated_roadmap,
        start_idx,
        goal_idx,
        start_connected,
        goal_connected,
    )


def find_shortest_path(roadmap, start_idx, goal_idx):
    best_cost = {start_idx: 0.0}
    previous = {}
    heap = [(0.0, start_idx)]

    # Find shortest path
    while heap:
        current_cost, node = heapq.heappop(heap)

        if node == goal_idx:
            break

        if current_cost > best_cost.get(node, float("inf")):
            continue

        for neighbor, weight in roadmap[node]:
            new_cost = current_cost + weight

            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                previous[neighbor] = node
                heapq.heappush(heap, (new_cost, neighbor))

    if goal_idx not in best_cost:
        return None

    path_indices = [goal_idx]
    current = goal_idx

    while current != start_idx:
        current = previous[current]
        path_indices.append(current)

    path_indices.reverse()
    return path_indices


def compute_path_length(path):
    if path is None or len(path) < 2:
        return 0.0

    total_length = 0.0
    for i in range(len(path) - 1):
        dx = path[i + 1][0] - path[i][0]
        dy = path[i + 1][1] - path[i][1]
        total_length += math.hypot(dx, dy)

    return total_length


def plan_prm(
    env,
    start,
    goal,
    num_samples=300,
    connection_radius=2.0,
    num_checks=30,
    rng=None,
):
    if rng is None:
        rng = np.random.default_rng()

    # Build roadmap
    points = sample_free_points(env, num_samples, rng)
    roadmap = build_roadmap(points, env, connection_radius, num_checks)
    stats = {
        "sampled_nodes": len(points),
        "roadmap_edges": count_edges(roadmap),
        "start_connected": False,
        "goal_connected": False,
    }

    (
        all_points,
        roadmap_with_query,
        start_idx,
        goal_idx,
        start_connected,
        goal_connected,
    ) = add_start_goal(
        points, roadmap, start, goal, env, connection_radius, num_checks
    )
    stats["start_connected"] = start_connected
    stats["goal_connected"] = goal_connected

    if all_points is None:
        return points, roadmap, None, stats

    # Search for a path
    path_indices = find_shortest_path(roadmap_with_query, start_idx, goal_idx)
    if path_indices is None:
        return all_points, roadmap_with_query, None, stats

    path = [all_points[i] for i in path_indices]
    return all_points, roadmap_with_query, path, stats
