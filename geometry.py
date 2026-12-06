"""Single-frame vanishing geometry. All tolerances scale with image diagonal."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Validation:
    status: str
    reason: str
    vp: np.ndarray | None = None
    solve_set: tuple = ()
    checks: tuple = ()


def solve_vp(fits):
    """Fit a finite VP in centered, scaled coordinates, or return (None, None)."""
    if len(fits) < 2:
        return None, None
    centers = np.array([f["c"] for f in fits])
    origin = centers.mean(axis=0)
    scale = max(1, np.linalg.norm(np.ptp(centers, axis=0)))
    normals = np.array([f["line"][:2] for f in fits])
    # Least squares in the image plane, with equal weight per physical line.
    b = np.einsum("ij,ij->i", normals, (centers - origin) / scale)
    v, _, rank, singular = np.linalg.lstsq(normals, b, rcond=1e-4)
    if rank < 2 or singular[-1] < 0.001 * singular[0] or not np.isfinite(v).all():
        return None, None
    vp = origin + v * scale
    return vp, np.abs(normals @ v - b) * scale


def segment(f):
    along = (f["pts"] - f["c"]) @ f["d"]
    return f["c"] + np.array([along.min(), along.max()])[:, None] * f["d"]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def ray_error(vp, center, target):
    direction = center - vp
    length = np.linalg.norm(direction)
    return abs(cross(direction, target - center)) / length if length else np.inf


def same_marking(a, b, scale):
    if a.get("marking_id") is not None and a["marking_id"] == b.get("marking_id"):
        return True
    # Check both ways, including disconnected spans. Near-indistinguishable
    # markings never count as independent evidence.
    return (abs(cross(a["d"], b["d"])) < 0.025 and
            max(np.max(np.abs(segment(b) @ a["line"][:2] + a["line"][2])),
                np.max(np.abs(segment(a) @ b["line"][:2] + b["line"][2]))) < 0.003 * scale)


def usable_vp(vp, players, shape):
    h, w = shape[:2]
    scale = np.hypot(w, h)
    return (vp is not None and np.isfinite(vp).all()
            and np.linalg.norm(vp - [w / 2, h / 2]) < 30 * scale
            and all(np.linalg.norm(vp - p) > 0.025 * scale for p in players))


def validate_geometry(fits, players, shape):
    scale = np.hypot(*shape[:2])
    unique = []
    for f in fits:
        if any(same_marking(f, g, scale) for g in unique):
            f["role"] = "duplicate"
        else:
            unique.append(f)
    solve_set = tuple(f for f in unique if not f.get("check_only"))
    checks = tuple(f for f in unique if f.get("check_only"))
    if len(solve_set) < 2:
        return Validation("failed", "Not enough distinct fit markings")
    for f in unique:
        span = np.linalg.norm(np.diff(segment(f), axis=0))
        if span < 0.015 * scale or f["rms"] > 0.0015 * scale or f.get("bend", 0) > 0.002 * scale:
            f["role"] = "rejected"
            return Validation("failed", f"Short or curved marking: {f['name']}")
    vp, _ = solve_vp(solve_set)
    if not usable_vp(vp, players, shape):
        return Validation("failed", "Degenerate or unsupported distant VP")
    if not checks and len(solve_set) == 2:
        return Validation("unverified", "No independent marking", vp, solve_set)

    # Explicit holdouts never enter the final fit. Also cross-check each fit
    # marking when there are enough other fit markings to predict it.
    trials = [(f, solve_set) for f in checks]
    if len(solve_set) >= 3:
        trials += [(f, tuple(g for g in solve_set if g is not f)) for f in solve_set]
    diagnostics = []
    for f, training in trials:
        v, _ = solve_vp(training)
        if not usable_vp(v, players, shape):
            return Validation("failed", f"Unstable holdout VP: {f['name']}",
                              solve_set=solve_set, checks=tuple(diagnostics))
        ends = segment(f)
        # Compare the projected ray with the visible paint around the player,
        # and compare near-player rays predicted by the two calibrations.
        for p in (players if len(players) else (f["c"],)):
            t = np.clip(((p - ends[0]) @ f["d"]) / np.linalg.norm(ends[1] - ends[0]), 0, 1)
            near = ends[0] + t * (ends[1] - ends[0])
            local = max(ray_error(v, f["c"], near),
                        *(ray_error(v, near, q) for q in ends))
            d = p - vp
            target = p + d / np.linalg.norm(d) * (0.085 * scale)
            drift = ray_error(v, p, target)
            diagnostics.append((f["name"], float(local), float(drift)))
        if max(max(row[1:]) for row in diagnostics) > 0.006 * scale:
            return Validation("failed", f"Holdout mismatch: {f['name']}",
                              solve_set=solve_set, checks=tuple(diagnostics))
    return Validation("verified", "Independent markings agree", vp, solve_set, tuple(diagnostics))
