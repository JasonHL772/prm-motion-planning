import random

from prm_planner import compute_path_length, distance, is_collision_free_segment


def cumulative_lengths(path):
    lengths = [0.0]

    for i in range(len(path) - 1):
        lengths.append(lengths[-1] + distance(path[i], path[i + 1]))

    return lengths


def interpolate_along_path(path, lengths, target_length):
    if target_length <= 0.0:
        return 0, path[0]

    if target_length >= lengths[-1]:
        return len(path) - 2, path[-1]

    for i in range(len(path) - 1):
        if lengths[i] <= target_length <= lengths[i + 1]:
            segment_length = lengths[i + 1] - lengths[i]
            if segment_length == 0.0:
                return i, path[i]

            ratio = (target_length - lengths[i]) / segment_length
            x = path[i][0] + ratio * (path[i + 1][0] - path[i][0])
            y = path[i][1] + ratio * (path[i + 1][1] - path[i][1])
            return i, (x, y)

    return len(path) - 2, path[-1]


def remove_duplicate_points(path, eps=1e-9):
    cleaned_path = [path[0]]

    for point in path[1:]:
        if distance(point, cleaned_path[-1]) > eps:
            cleaned_path.append(point)

    return cleaned_path


def shortcut_path(path, env, num_iters=200, num_checks=30, rng=None):
    if path is None:
        return None

    if len(path) < 3:
        return list(path)

    if rng is None:
        rng = random.Random()

    new_path = list(path)

    # Shortcut the path
    for _ in range(num_iters):
        if len(new_path) < 3:
            break

        lengths = cumulative_lengths(new_path)
        total_length = lengths[-1]
        if total_length == 0.0:
            break

        s1, s2 = sorted([rng.uniform(0.0, total_length), rng.uniform(0.0, total_length)])
        if s2 - s1 < 1e-6:
            continue

        first_seg, first_point = interpolate_along_path(new_path, lengths, s1)
        second_seg, second_point = interpolate_along_path(new_path, lengths, s2)

        if second_seg < first_seg:
            continue

        if not is_collision_free_segment(first_point, second_point, env, num_checks):
            continue

        candidate = (
            new_path[: first_seg + 1]
            + [first_point, second_point]
            + new_path[second_seg + 1 :]
        )
        candidate = remove_duplicate_points(candidate)

        old_length = compute_path_length(new_path)
        new_length = compute_path_length(candidate)
        if new_length + 1e-6 < old_length:
            new_path = candidate

    return new_path
