"""Method 2: NonLinLoc-style 3D Oct-Tree Importance Sampling with EDT / L2 Likelihood."""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import chi2

from core.specimen_geometry import is_inside_specimen


def _eval_log_likelihood(
    centers: np.ndarray,
    t_obs: np.ndarray,
    sensors_valid: np.ndarray,
    vp: float,
    sigma_t: float,
    likelihood: str,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    dt_obs_pairs: np.ndarray,
) -> np.ndarray:
    """Evaluate log-likelihood at an array of 3D candidate points (M, 3)."""
    dists = np.linalg.norm(centers[:, None, :] - sensors_valid[None, :, :], axis=2)
    t_pred = dists / vp

    if likelihood.lower() == "edt":
        # Lomax (2005) Equal Differential Time (EDT) likelihood
        dt_pred = t_pred[:, pair_a] - t_pred[:, pair_b]
        diff = dt_obs_pairs[None, :] - dt_pred
        var_pair = 2.0 * (sigma_t**2)
        edt_sum = np.sum(np.exp(-0.5 * (diff * diff) / var_pair), axis=1)
        return float(len(t_obs)) * np.log(np.maximum(edt_sum, 1e-300))

    # Classic L2 Gaussian residual likelihood (marginalized over t0)
    diff = t_obs[None, :] - t_pred
    res = diff - np.mean(diff, axis=1, keepdims=True)
    return -0.5 * np.sum((res / sigma_t) ** 2, axis=1)


def nonlinloc_octree_single(
    arrivals_us: np.ndarray,
    mask: np.ndarray,
    sensors: np.ndarray,
    bounds: np.ndarray,
    vp: float = 1.6,
    sigma_t: float = 2.0,
    likelihood: str = "edt",
    n_init: Tuple[int, int, int] = (5, 10, 5),
    n_subdiv: int = 500,
    n_scatter: int = 300,
    geom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run NonLinLoc-style Oct-Tree adaptive 3D probabilistic localization."""
    valid = np.asarray(mask, dtype=bool) & np.isfinite(arrivals_us)
    k_valid = int(np.sum(valid))
    if k_valid < 4:
        return {"valid": False, "reason": "Fewer than 4 valid channels"}

    t_obs = np.asarray(arrivals_us[valid], dtype=np.float64)
    s_valid = np.asarray(sensors[valid], dtype=np.float64)

    pair_a_list, pair_b_list = [], []
    for a in range(k_valid):
        for b in range(a + 1, k_valid):
            pair_a_list.append(a)
            pair_b_list.append(b)
    pair_a = np.array(pair_a_list, dtype=np.int32)
    pair_b = np.array(pair_b_list, dtype=np.int32)
    dt_obs_pairs = t_obs[pair_a] - t_obs[pair_b]

    # Build initial coarse partition cells
    xs = np.linspace(bounds[0, 0], bounds[0, 1], n_init[0] + 1)
    ys = np.linspace(bounds[1, 0], bounds[1, 1], n_init[1] + 1)
    zs = np.linspace(bounds[2, 0], bounds[2, 1], n_init[2] + 1)

    init_cells = []
    init_centers = []
    init_log_vols = []
    for ix in range(n_init[0]):
        for iy in range(n_init[1]):
            for iz in range(n_init[2]):
                x0, x1 = xs[ix], xs[ix + 1]
                y0, y1 = ys[iy], ys[iy + 1]
                z0, z1 = zs[iz], zs[iz + 1]
                init_cells.append((x0, x1, y0, y1, z0, z1))
                init_centers.append([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
                init_log_vols.append(np.log((x1 - x0) * (y1 - y0) * (z1 - z0)))

    init_centers_arr = np.asarray(init_centers, dtype=np.float64)
    init_ll = _eval_log_likelihood(
        init_centers_arr, t_obs, s_valid, vp, sigma_t, likelihood, pair_a, pair_b, dt_obs_pairs
    )
    use_geom_mask = geom is not None and geom.get("shape", "cuboid") != "cuboid"
    if use_geom_mask:
        cell_diag = float(
            np.linalg.norm([(xs[1] - xs[0]), (ys[1] - ys[0]), (zs[1] - zs[0])])
        )
        in_init = is_inside_specimen(init_centers_arr, geom, tol=0.55 * cell_diag)
        init_ll = np.where(in_init, init_ll, -1e9)

    heap: List[Tuple[float, int, Tuple[float, ...], float, float]] = []
    counter = 0
    for cell, ll, lv in zip(init_cells, init_ll, init_log_vols):
        heapq.heappush(heap, (-(float(ll) + float(lv)), counter, cell, float(ll), float(lv)))
        counter += 1

    log_eighth = float(np.log(0.125))
    offsets = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ],
        dtype=np.float64,
    )

    for _ in range(int(n_subdiv)):
        _, _, (x0, x1, y0, y1, z0, z1), _, lv = heapq.heappop(heap)
        hx = (x1 - x0) * 0.5
        hy = (y1 - y0) * 0.5
        hz = (z1 - z0) * 0.5
        child_lv = lv + log_eighth

        child_centers = np.column_stack(
            [
                x0 + (offsets[:, 0] + 0.5) * hx,
                y0 + (offsets[:, 1] + 0.5) * hy,
                z0 + (offsets[:, 2] + 0.5) * hz,
            ]
        )
        child_lls = _eval_log_likelihood(
            child_centers, t_obs, s_valid, vp, sigma_t, likelihood, pair_a, pair_b, dt_obs_pairs
        )
        if use_geom_mask:
            c_diag = float(np.linalg.norm([hx, hy, hz]))
            in_ch = is_inside_specimen(child_centers, geom, tol=0.55 * c_diag)
            child_lls = np.where(in_ch, child_lls, -1e9)

        for idx in range(8):
            ox, oy, oz = offsets[idx]
            c_box = (
                x0 + ox * hx,
                x0 + (ox + 1.0) * hx,
                y0 + oy * hy,
                y0 + (oy + 1.0) * hy,
                z0 + oz * hz,
                z0 + (oz + 1.0) * hz,
            )
            cll = float(child_lls[idx])
            heapq.heappush(heap, (-(cll + child_lv), counter, c_box, cll, child_lv))
            counter += 1

    # Extract leaf cells and normalize posterior cell weights
    n_leaves = len(heap)
    centers = np.empty((n_leaves, 3), dtype=np.float64)
    lls = np.empty(n_leaves, dtype=np.float64)
    log_masses = np.empty(n_leaves, dtype=np.float64)

    for i, (_, _, (x0, x1, y0, y1, z0, z1), ll, lv) in enumerate(heap):
        centers[i, 0] = 0.5 * (x0 + x1)
        centers[i, 1] = 0.5 * (y0 + y1)
        centers[i, 2] = 0.5 * (z0 + z1)
        lls[i] = ll
        log_masses[i] = ll + lv

    if use_geom_mask:
        in_leaf = is_inside_specimen(centers, geom, tol=1e-6)
        if np.any(in_leaf):
            lls = np.where(in_leaf, lls, -1e9)
            log_masses = np.where(in_leaf, log_masses, -1e9)

    best_idx = int(np.argmax(lls))
    x_ml = centers[best_idx].copy()

    max_lm = float(np.max(log_masses))
    w = np.exp(log_masses - max_lm)
    w /= np.sum(w)

    x_exp = np.sum(centers * w[:, None], axis=0)
    diff_c = centers - x_exp[None, :]
    cov = (diff_c.T * w[None, :]) @ diff_c + np.eye(3) * 1e-6

    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    scale_68 = float(np.sqrt(chi2.ppf(0.6827, df=3)))
    scale_95 = float(np.sqrt(chi2.ppf(0.95, df=3)))

    ellipsoid_68 = {
        "center": x_exp.copy(),
        "radii": np.sqrt(eigvals) * scale_68,
        "axes": eigvecs,
    }
    ellipsoid_95 = {
        "center": x_exp.copy(),
        "radii": np.sqrt(eigvals) * scale_95,
        "axes": eigvecs,
    }

    # Travel-time RMS at maximum-likelihood point
    pred_ml = np.linalg.norm(x_ml[None, :] - s_valid, axis=1) / vp
    res_ml = (t_obs - pred_ml) - np.mean(t_obs - pred_ml)
    rms_us = float(np.sqrt(np.mean(res_ml * res_ml)))

    # Keep top-probability Oct-Tree cells for 3D cloud rendering
    k_keep = min(int(n_scatter), n_leaves)
    top_idx = np.argpartition(w, -k_keep)[-k_keep:]
    top_idx = top_idx[np.argsort(w[top_idx])[::-1]]

    return {
        "valid": True,
        "x_ml": x_ml,
        "x_exp": x_exp,
        "cov": cov,
        "std_xyz": np.sqrt(np.diag(cov)),
        "rms_us": rms_us,
        "ellipsoid_68": ellipsoid_68,
        "ellipsoid_95": ellipsoid_95,
        "scatter_pts": centers[top_idx],
        "scatter_w": w[top_idx],
        "n_leaves": n_leaves,
        "likelihood": likelihood,
        "vp": float(vp),
    }


def nonlinloc_octree_batch(
    arrivals_us: np.ndarray,
    channel_mask: np.ndarray,
    sensors: np.ndarray,
    bounds: np.ndarray,
    vp: float = 1.6,
    sigma_t: float = 2.0,
    likelihood: str = "edt",
    n_subdiv: int = 450,
    geom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run NonLinLoc Oct-Tree localization across all events."""
    n_ev = arrivals_us.shape[0]
    locs_ml = np.full((n_ev, 3), np.nan, dtype=np.float64)
    locs_exp = np.full((n_ev, 3), np.nan, dtype=np.float64)
    stds = np.full((n_ev, 3), np.nan, dtype=np.float64)
    rms_arr = np.full(n_ev, np.nan, dtype=np.float64)
    valid_arr = np.zeros(n_ev, dtype=bool)
    details: List[Dict[str, Any]] = []

    for i in range(n_ev):
        res = nonlinloc_octree_single(
            arrivals_us[i],
            channel_mask[i],
            sensors,
            bounds,
            vp=vp,
            sigma_t=sigma_t,
            likelihood=likelihood,
            n_subdiv=n_subdiv,
            geom=geom,
        )
        details.append(res)
        if res["valid"]:
            valid_arr[i] = True
            locs_ml[i] = res["x_ml"]
            locs_exp[i] = res["x_exp"]
            stds[i] = res["std_xyz"]
            rms_arr[i] = res["rms_us"]

    return {
        "locs_ml": locs_ml,
        "locs_exp": locs_exp,
        "stds": stds,
        "rms_us": rms_arr,
        "valid": valid_arr,
        "details": details,
    }
