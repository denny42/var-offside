"""Detect paint on a single frame, then propose distinct vanishing families."""
from itertools import combinations

import cv2
import numpy as np

from geometry import cross, same_marking, segment, solve_vp, validate_geometry


def paint_masks(hsv):
    h, s, v = cv2.split(hsv)
    return {
        "white": (s < 85) & (v > 145) & ~((h > 40) & (h < 90) & (s > 30)),
        "yellow": (h >= 15) & (h < 42) & (s > 75) & (v > 110),
        "red": ((h < 12) | (h > 165)) & (s > 100) & (v > 105),
        "blue": (h > 87) & (h < 133) & (s > 85) & (v > 85),
    }


def detect_specs(img, fit_reference, build_features):
    """Find grass-backed segments and snap with the existing ridge tracer."""
    h, w = img.shape[:2]
    ratio = min(1.0, 1400 / max(h, w))
    small = cv2.resize(img, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    diag = np.hypot(sh, sw)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    grass = ((hue > 35) & (hue < 90) & (sat > 45) & (val > 38)).astype(np.float32)
    radius = max(7, round(diag * 0.014)) | 1
    surround = cv2.blur(grass, (radius, radius)) > 0.36
    feats = build_features(small)
    order = []
    raw = []
    support = {}
    for color, mask in paint_masks(hsv).items():
        mask = (mask & surround).astype(np.uint8) * 255
        support[color] = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        lines = cv2.HoughLinesP(mask, 1, np.pi / 720, max(20, int(diag * 0.023)),
                               minLineLength=max(24, int(diag * 0.024)),
                               maxLineGap=max(5, int(diag * 0.014)))
        if lines is not None:
            colored = [(float(np.linalg.norm(a[1] - a[0])), color, a)
                       for a in lines.reshape(-1, 2, 2)]
            raw.extend(sorted(colored, key=lambda t: -t[0])[:90])
    # Keep the longest usable visible segment for each physical marking. This
    # combines fragment identities without tracing through their occlusions.
    for length, color, anchors in sorted(raw, key=lambda t: -t[0]):
        axis = "h" if abs(anchors[1, 0] - anchors[0, 0]) >= abs(anchors[1, 1] - anchors[0, 1]) else "v"
        spec = dict(name=f"auto-{len(order) + 1}", feature=color, axis=axis,
                    anchors=anchors.tolist(), win=max(3, round(diag * 0.004)),
                    barw=max(2, round(diag * 0.0045)), minc=6)
        f = fit_reference(feats, spec, diag)
        if f is None or len(f["pts"]) < 0.28 * length or f["bend"] > 0.002 * diag:
            continue
        a, b = segment(f)
        n = max(2, round(np.linalg.norm(b - a)))
        path = np.linspace(a, b, n)
        sample = np.rint(path).astype(int)
        x = np.clip(sample[:, 0], 0, sw - 1)
        y = np.clip(sample[:, 1], 0, sh - 1)
        seen = np.flatnonzero(support[color][y, x])
        spans = np.split(seen, np.where(np.diff(seen) > max(4, 0.012 * diag))[0] + 1)
        best = max(spans, key=len)
        if len(best) < max(21, 0.022 * diag):
            continue
        if best[-1] - best[0] < (n - 1) * 0.9:
            spec["anchors"] = path[[best[0], best[-1]]].tolist()
            f = fit_reference(feats, spec, diag)
            if f is None or f["bend"] > 0.002 * diag:
                continue
        if sum(s["feature"] == color for s, _ in order) >= 12:
            continue
        if any(same_marking(f, g, diag) for _, g in order):
            continue
        order.append((spec, f))
        if len(order) >= 36:
            break
    scale = np.array([w / sw, h / sh])
    full_diag = np.hypot(h, w)
    for spec, f in order:
        spec["anchors"] = (segment(f) * scale).tolist()
        spec["win"] = max(3, round(full_diag * 0.004))
        spec["barw"] = max(2, round(full_diag * 0.0045))
    return [spec for spec, _ in order]


def families(fits, shape):
    h, w = shape[:2]
    scale = np.hypot(h, w)
    result = set()
    for i, j in combinations(range(len(fits)), 2):
        # Paint identity can exclude another field, but cannot establish a
        # direction. That still needs convergence, holdouts and a field cue.
        color = fits[i]["feature"]
        if fits[j]["feature"] != color:
            continue
        vp, _ = solve_vp([fits[i], fits[j]])
        if vp is None or np.linalg.norm(vp - [w / 2, h / 2]) > 30 * scale:
            continue
        group = []
        for k, f in enumerate(fits):
            if f["feature"] != color:
                continue
            d = f["c"] - vp
            if (np.linalg.norm(d) > 0.025 * scale and
                    abs(cross(d, f["d"])) < 0.05 * np.linalg.norm(d)):
                group.append(k)
        if i in group and j in group and len(group) >= 3:
            result.add(tuple(group))
    verified = [g for g in result if validate_geometry(
        [dict(fits[i], check_only=False) for i in g], (), shape).status == "verified"]
    return sorted((g for g in verified if not any(set(g) < set(other) for other in verified)),
                  key=lambda g: (-len(g), g))


def point_segment_distance(p, ends):
    a, b = ends
    d = b - a
    return np.linalg.norm(p - (a + np.clip((p - a) @ d / (d @ d), 0, 1) * d))


def midfield_candidates(img, fits):
    """Look for a painted centre circle straddling a straight diameter."""
    h, w = img.shape[:2]
    ratio = min(1.0, 1000 / max(h, w))
    small = cv2.resize(img, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    diag = np.hypot(*small.shape[:2])
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    green = ((hue > 35) & (hue < 90) & (sat > 45) & (val > 38)).astype(np.float32)
    radius = max(7, round(diag * 0.014)) | 1
    grass_backed = cv2.blur(green, (radius, radius)) > 0.36
    masks = paint_masks(hsv)
    found = set()
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    unit_circle = np.array([np.cos(angles), np.sin(angles)]).T
    for i, f in enumerate(fits):
        ends = segment(f) * ratio
        mask = (masks[f["feature"]] & grass_backed).astype(np.uint8)
        near_paint = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        cut = mask.copy()
        a, b = np.rint(ends).astype(int)
        cv2.line(cut, tuple(a), tuple(b), 0, max(7, round(0.009 * diag)))
        contours, _ = cv2.findContours(cut, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < max(30, 0.04 * diag):
                continue
            center, diameters, angle = cv2.fitEllipse(contour)
            minor, major = sorted(diameters)
            if not 0.022 * diag < minor <= major < 0.45 * diag or minor < 0.18 * major:
                continue
            center = np.array(center)
            if point_segment_distance(center, ends) > 0.15 * minor:
                continue
            t = np.deg2rad(angle)
            rotate = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            path = (unit_circle * (np.array(diameters) / 2)) @ rotate.T + center
            # The straight marking extends on both sides of the circle.
            d = f["d"]
            reach = np.max(np.abs((path - center) @ d))
            along = (ends - center) @ d
            if not (along.min() < -1.05 * reach and along.max() > 1.05 * reach):
                continue
            x, y = np.rint(path).astype(int).T
            if x.min() < 0 or y.min() < 0 or x.max() >= small.shape[1] or y.max() >= small.shape[0]:
                continue
            coverage = near_paint[y, x]
            if coverage.mean() >= 0.76 and min(q.mean() for q in np.array_split(coverage, 4)) >= 0.52:
                found.add(i)
                break
    return found


def choose_family(fits, groups, shape, confirmed_point=None, midfield=()):
    """A human-confirmed transverse line or unambiguous box topology is required."""
    scale = np.hypot(*shape[:2])
    if confirmed_point is not None and fits:
        distances = sorted((point_segment_distance(confirmed_point, segment(f)), i)
                           for i, f in enumerate(fits))
        dist, nearest = distances[0]
        if dist > 0.012 * scale or (len(distances) > 1 and distances[1][0] - dist < 0.002 * scale):
            return None
        choices = [g for g in groups if nearest in g and len(g) >= 3]
        # A marking can belong to only one supported family. Don't force a
        # choice if a single click still leaves competing solutions.
        return choices[0] if len(choices) == 1 else None

    # A box front has two endpoints meeting longitudinal paint. Require two
    # nested fronts of the same paint with distinct, converging side pairs.
    # A long straight line or same-colored consensus alone has no field identity.
    segments = [segment(f) for f in fits]
    def side_pairs(front, excluded):
        joints = []
        a, b = segments[front]
        for i, f in enumerate(fits):
            if (i in excluded or f["feature"] != fits[front]["feature"]
                    or abs(cross(f["d"], fits[front]["d"])) <= 0.10):
                continue
            q = np.cross(f["line"], fits[front]["line"])
            p = q[:2] / q[2]
            if (point_segment_distance(p, segments[front]) < 0.009 * scale
                    and min(np.linalg.norm(segments[i] - p, axis=1)) < 0.009 * scale):
                joints.append((i, p))
        return [(i, j, p, q) for (i, p), (j, q) in combinations(joints, 2)
                if np.linalg.norm(q - p) > 0.60 * np.linalg.norm(b - a)]

    qualified = []
    for group in groups:
        if len(group) < 3:
            continue
        for a, b in combinations(group, 2):
            if fits[a]["feature"] != fits[b]["feature"]:
                continue
            vp, _ = solve_vp([fits[a], fits[b]])
            if vp is None:
                continue
            # The longitudinal side pairs must not be the four edges of a
            # single rectangle.
            for i, j, p, q in side_pairs(a, group):
                for k, m, r, t in side_pairs(b, group):
                    pair_a, pair_b = (i, j), (k, m)
                    if set(pair_a) & set(pair_b):
                        continue
                    side_ids = pair_a + pair_b
                    v, _ = solve_vp([fits[i] for i in side_ids])
                    if v is None:
                        continue
                    if any(abs((v - fits[i]["c"]) @ fits[i]["line"][:2]) > 0.004 * scale
                           for i in side_ids):
                        continue
                    # Both boxes must open in the same longitudinal direction
                    # and the shorter front's sides must lie inside the other
                    # box when projected onto its transverse line.
                    def opens_towards_vp(joints, pair):
                        return [np.linalg.norm(segments[i] - v, axis=1).mean()
                                < np.linalg.norm(p - v) for p, i in zip(joints, pair)]
                    directions = opens_towards_vp((p, q), pair_a) + opens_towards_vp((r, t), pair_b)
                    if not (all(directions) or not any(directions)):
                        continue
                    outer, inner_sides = ((a, pair_b)
                        if np.linalg.norm(np.diff(segments[a], axis=0)) >= np.linalg.norm(np.diff(segments[b], axis=0))
                        else (b, pair_a))
                    l = fits[outer]["line"]
                    projected = []
                    for i in inner_sides:
                        q = np.cross(l, fits[i]["line"])
                        if abs(q[2]) > 1e-8:
                            projected.append(point_segment_distance(q[:2] / q[2], segments[outer]))
                    if len(projected) == 2 and max(projected) < 0.009 * scale:
                        qualified.append(group)
    boxes = set(qualified)
    centered = {g for g in groups if len(g) >= 3 and set(g).intersection(midfield)}
    # If both cues are visible they must agree. Conflicting pitches or
    # competing semantic hypotheses are left for the operator to confirm.
    if centered:
        return next(iter(centered)) if len(centered) == 1 and (not boxes or centered <= boxes) else None
    return next(iter(boxes)) if len(boxes) == 1 else None
