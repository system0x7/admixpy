"""Local source sensitivity with the fitted residual covariance held fixed."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import helmert


def validate_threshold(value):
    if value is not None and (isinstance(value, (bool, np.bool_)) or not 0 < value <= 1):
        raise ValueError("resolution_threshold must be in (0, 1] or None")


def _directions(profiles, covariance):
    """Return weight perturbations per noise unit and unobservable directions."""
    values, vectors = np.linalg.eigh(covariance)
    if values[0] <= max(0., values[-1] * 1e-10):
        raise ValueError("singular residual covariance")
    basis = helmert(len(profiles))
    # Center explicitly so identical profiles cancel even with large shared offsets.
    design = basis @ (profiles - profiles[0]) @ vectors / np.sqrt(values)
    u, s, _ = np.linalg.svd(design, full_matrices=design.shape[0] > design.shape[1])
    rank = int(np.sum(s > np.finfo(float).eps * max(design.shape) * s[0]))
    axes = basis.T @ u
    return axes[:, :rank] / s[:rank], axes[:, rank:]


def source_resolution(sources, weights, profiles, covariance, threshold, *, available=True):
    """Profile every pair while allowing all other weights to vary at fixed sum."""
    if threshold is None:
        return None
    columns = ["source_a", "source_b", "combined_weight", "split_noise", "sum_noise",
               "status", "threshold"]
    if len(sources) < 2:
        return pd.DataFrame(columns=columns)
    if available and np.isfinite(covariance).all() and np.isfinite(profiles).all():
        try:
            shifts, null = _directions(profiles, covariance)
        except (ValueError, np.linalg.LinAlgError):
            available = False
    else:
        available = False

    def noise(i, j, sign):
        if np.linalg.norm(null[i] + sign * null[j]) > 1e-10:
            return np.inf
        return float(np.linalg.norm(shifts[i] + sign * shifts[j]))

    infeasible = np.any((weights < 0) | (weights > 1))
    rows = []
    for i, j in combinations(range(len(sources)), 2):
        split = total = np.nan
        status = "unavailable"
        if available:
            split = noise(i, j, -1) / 2
            # A two-source sum is fixed by construction.
            total = noise(i, j, 1) if len(sources) > 2 else np.nan
            if split > threshold:
                status = "prefer sum" if total <= threshold else "weak split"
            else:
                status = "weak sum" if total > threshold else "within tolerance"
            if infeasible:
                status += " (infeasible fit)"
        rows.append((sources[i], sources[j], weights[i] + weights[j],
                     split, total, status, threshold))
    return pd.DataFrame(rows, columns=columns)


def resolution_lines(table):
    if table is None or table.empty:
        return []
    shown = table.sort_values("split_noise", ascending=False, kind="stable").head(8)
    title = f"Source resolution (local sensitivity, tolerance {table.threshold.iloc[0]:.1%})"
    if len(table) > len(shown):
        title += f"  8 of {len(table)} pairs shown, see result.resolution"
    return ["", title, shown.drop(columns="threshold").to_string(
        index=False, na_rep="—", float_format=lambda x: f"{x:.3g}" if np.isfinite(x) else "unbounded")]
