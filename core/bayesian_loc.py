"""Method 1: 3D Bayesian Joint Localization P(x, y, z, Vp | D) & Averbuch (2025) 2D Demo."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.specimen_geometry import is_inside_specimen


def precompute_grid(
    bounds: np.ndarray,
    sensors: np.ndarray,
    dx: float = 2.5,
    geom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Precompute 3D grid coordinates, interior domain mask, and distances to every AE sensor."""
    nx = max(5, int(round((bounds[0, 1] - bounds[0, 0]) / dx)) + 1)
    ny = max(5, int(round((bounds[1, 1] - bounds[1, 0]) / dx)) + 1)
    nz = max(5, int(round((bounds[2, 1] - bounds[2, 0]) / dx)) + 1)

    gx = np.linspace(bounds[0, 0], bounds[0, 1], nx)
    gy = np.linspace(bounds[1, 0], bounds[1, 1], ny)
    gz = np.linspace(bounds[2, 0], bounds[2, 1], nz)

    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    pts = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)  # (N_grid, 3)
    dists = np.linalg.norm(pts[:, None, :] - sensors[None, :, :], axis=2)  # (N_grid, M)
    inside_mask = is_inside_specimen(pts, geom, tol=0.25 * dx) if geom is not None else np.ones(len(pts), dtype=bool)
    return {
        "gx": gx,
        "gy": gy,
        "gz": gz,
        "shape": (nx, ny, nz),
        "pts": pts,
        "dists": dists,
        "inside_mask": inside_mask,
        "dx": float(dx),
    }


def bayesian_localize_3d(
    arrivals_us: np.ndarray,
    mask: np.ndarray,
    sensors: np.ndarray,
    bounds: np.ndarray,
    vp_range: Tuple[float, float] = (0.8, 3.2),
    n_vp: int = 25,
    sigma_t: float = 2.0,
    dx: float = 2.5,
    grid_cache: Optional[Dict[str, Any]] = None,
    geom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """3D Bayesian joint inversion of source location (x, y, z) and P-wave velocity Vp.

    Uses analytically t0-marginalized arrival-time residuals (mathematically equivalent
    to all-pairs TDOA Gaussian likelihood) with a uniform prior over the specimen volume
    and velocity interval.
    """
    valid = np.asarray(mask, dtype=bool) & np.isfinite(arrivals_us)
    if int(np.sum(valid)) < 4:
        return {"valid": False, "reason": "Fewer than 4 valid channels"}

    if grid_cache is None:
        grid_cache = precompute_grid(bounds, sensors, dx=dx, geom=geom)

    t_obs = np.asarray(arrivals_us[valid], dtype=np.float64)
    d_sub = grid_cache["dists"][:, valid]  # (N_grid, K)
    pts = grid_cache["pts"]
    shape = grid_cache["shape"]
    inside_mask = grid_cache.get("inside_mask", np.ones(len(pts), dtype=bool))

    vp_grid = np.linspace(float(vp_range[0]), float(vp_range[1]), int(n_vp))
    inv_2sig2 = 0.5 / (float(sigma_t) ** 2)

    logL = np.empty((len(vp_grid), len(pts)), dtype=np.float64)
    for k, vp in enumerate(vp_grid):
        pred = d_sub / vp
        diff = t_obs[None, :] - pred
        res = diff - np.mean(diff, axis=1, keepdims=True)
        logL[k] = -inv_2sig2 * np.sum(res * res, axis=1)
        if not np.all(inside_mask):
            logL[k, ~inside_mask] = -np.inf

    # Joint MAP over (vp, x, y, z) on coarse grid, then local sub-grid refinement
    flat_best = int(np.argmax(logL))
    best_vk, best_g = np.unravel_index(flat_best, logL.shape)
    vp_map = float(vp_grid[best_vk])
    x_map = pts[best_g].copy()

    # Fast local sub-grid refinement around coarse MAP (sub-millimeter precision)
    step = float(grid_cache["dx"])
    rx = np.linspace(max(bounds[0, 0], x_map[0] - step), min(bounds[0, 1], x_map[0] + step), 7)
    ry = np.linspace(max(bounds[1, 0], x_map[1] - step), min(bounds[1, 1], x_map[1] + step), 7)
    rz = np.linspace(max(bounds[2, 0], x_map[2] - step), min(bounds[2, 1], x_map[2] + step), 7)
    RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing="ij")
    rpts = np.stack([RX.ravel(), RY.ravel(), RZ.ravel()], axis=1)
    if geom is not None and geom.get("shape", "cuboid") != "cuboid":
        r_in = is_inside_specimen(rpts, geom, tol=1e-6)
        if np.any(r_in):
            rpts = rpts[r_in]
    rdists = np.linalg.norm(rpts[:, None, :] - sensors[valid][None, :, :], axis=2)
    dvp = (vp_grid[-1] - vp_grid[0]) / max(len(vp_grid) - 1, 1)
    rvps = np.linspace(max(vp_grid[0], vp_map - dvp), min(vp_grid[-1], vp_map + dvp), 7)
    best_ref_ll = -np.inf
    for rvp in rvps:
        rpred = rdists / rvp
        rdiff = t_obs[None, :] - rpred
        rres = rdiff - np.mean(rdiff, axis=1, keepdims=True)
        rll = -inv_2sig2 * np.sum(rres * rres, axis=1)
        idx_r = int(np.argmax(rll))
        if float(rll[idx_r]) > best_ref_ll:
            best_ref_ll = float(rll[idx_r])
            x_map = rpts[idx_r].copy()
            vp_map = float(rvp)

    # Numerically stable log-sum-exp marginalization
    max_ll = float(np.max(logL))
    w_joint = np.exp(logL - max_ll)
    w_joint /= np.sum(w_joint)

    # Marginal spatial posterior P(x, y, z | D)
    p_xyz_flat = np.sum(w_joint, axis=0)
    p_xyz_flat /= np.sum(p_xyz_flat)
    p_xyz = p_xyz_flat.reshape(shape)

    # Marginal velocity posterior P(Vp | D)
    vp_pdf = np.sum(w_joint, axis=1)
    vp_pdf /= np.sum(vp_pdf)

    x_mean = np.sum(pts * p_xyz_flat[:, None], axis=0)
    var_xyz = np.sum(((pts - x_mean[None, :]) ** 2) * p_xyz_flat[:, None], axis=0)
    std_xyz = np.sqrt(np.maximum(var_xyz, 0.0))

    vp_mean = float(np.sum(vp_grid * vp_pdf))
    vp_std = float(np.sqrt(max(0.0, np.sum(((vp_grid - vp_mean) ** 2) * vp_pdf))))

    # Travel-time RMS at MAP estimate
    pred_map = np.linalg.norm(x_map[None, :] - sensors[valid], axis=1) / vp_map
    res_map = (t_obs - pred_map) - np.mean(t_obs - pred_map)
    rms_us = float(np.sqrt(np.mean(res_map * res_map)))

    # 2D marginal slices normalized to [0, 1] for contour visualization
    slice_xy = np.sum(p_xyz, axis=2)
    slice_xy = slice_xy / (np.max(slice_xy) + 1e-30)
    slice_xz = np.sum(p_xyz, axis=1)
    slice_xz = slice_xz / (np.max(slice_xz) + 1e-30)
    slice_yz = np.sum(p_xyz, axis=0)
    slice_yz = slice_yz / (np.max(slice_yz) + 1e-30)

    return {
        "valid": True,
        "x_map": x_map,
        "x_mean": x_mean,
        "std_xyz": std_xyz,
        "vp_map": vp_map,
        "vp_mean": vp_mean,
        "vp_std": vp_std,
        "rms_us": rms_us,
        "vp_grid": vp_grid,
        "vp_pdf": vp_pdf,
        "gx": grid_cache["gx"],
        "gy": grid_cache["gy"],
        "gz": grid_cache["gz"],
        "slice_xy": slice_xy,
        "slice_xz": slice_xz,
        "slice_yz": slice_yz,
    }


def bayesian_localize_batch(
    arrivals_us: np.ndarray,
    channel_mask: np.ndarray,
    sensors: np.ndarray,
    bounds: np.ndarray,
    vp_range: Tuple[float, float] = (0.8, 3.2),
    n_vp: int = 25,
    sigma_t: float = 2.0,
    dx: float = 2.5,
    geom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run 3D Bayesian joint localization across all events in a dataset."""
    grid_cache = precompute_grid(bounds, sensors, dx=dx, geom=geom)
    n_ev = arrivals_us.shape[0]

    locs_map = np.full((n_ev, 3), np.nan, dtype=np.float64)
    locs_mean = np.full((n_ev, 3), np.nan, dtype=np.float64)
    stds = np.full((n_ev, 3), np.nan, dtype=np.float64)
    vp_maps = np.full(n_ev, np.nan, dtype=np.float64)
    vp_means = np.full(n_ev, np.nan, dtype=np.float64)
    rms_arr = np.full(n_ev, np.nan, dtype=np.float64)
    valid_arr = np.zeros(n_ev, dtype=bool)
    details: List[Dict[str, Any]] = []

    for i in range(n_ev):
        res = bayesian_localize_3d(
            arrivals_us[i],
            channel_mask[i],
            sensors,
            bounds,
            vp_range=vp_range,
            n_vp=n_vp,
            sigma_t=sigma_t,
            dx=dx,
            grid_cache=grid_cache,
            geom=geom,
        )
        details.append(res)
        if res["valid"]:
            valid_arr[i] = True
            locs_map[i] = res["x_map"]
            locs_mean[i] = res["x_mean"]
            stds[i] = res["std_xyz"]
            vp_maps[i] = res["vp_map"]
            vp_means[i] = res["vp_mean"]
            rms_arr[i] = res["rms_us"]

    return {
        "locs_map": locs_map,
        "locs_mean": locs_mean,
        "stds": stds,
        "vp_maps": vp_maps,
        "vp_means": vp_means,
        "rms_us": rms_arr,
        "valid": valid_arr,
        "details": details,
    }


def run_averbuch_2025_2d_demo(seed: int = 42) -> Dict[str, Any]:
    """Pure-Python reproduction of Averbuch et al. (2025) 2D TDOA vs TDOA+Azimuth demo."""
    rng = np.random.default_rng(seed)
    stations = {
        "PALAOA": np.array([-8.0, 2.5]),
        "IS27+VNA1": np.array([-5.5, -18.5]),
        "VNA+VNA2": np.array([12.0, -44.0]),
    }
    sta_names = list(stations.keys())
    sta_xy = np.array([stations[k] for k in sta_names])

    true_src = np.array([0.0, 0.0])
    true_c = 0.330  # km/s
    dists = np.linalg.norm(true_src - sta_xy, axis=1)
    true_t = dists / true_c

    pairs = [(0, 1), (0, 2), (1, 2)]
    sigma_tdoa = 1.2
    sigma_az = 2.0

    obs_tdoa = np.array([true_t[i] - true_t[j] for i, j in pairs]) + rng.normal(
        0, sigma_tdoa * 0.4, len(pairs)
    )
    vec_to_src = true_src - sta_xy
    true_az = np.degrees(np.arctan2(vec_to_src[:, 0], vec_to_src[:, 1])) % 360.0
    obs_az = (true_az + rng.normal(0, sigma_az * 0.4, len(sta_names))) % 360.0

    gx = np.linspace(-3.0, 3.0, 121)
    gy = np.linspace(-3.0, 3.0, 121)
    gc = np.linspace(0.315, 0.345, 25)
    XX, YY = np.meshgrid(gx, gy)

    grid_dx = XX[None, :, :] - sta_xy[:, 0, None, None]
    grid_dy = YY[None, :, :] - sta_xy[:, 1, None, None]
    grid_dists = np.sqrt(grid_dx**2 + grid_dy**2)
    grid_az = np.degrees(np.arctan2(grid_dx, grid_dy)) % 360.0

    az_diff = (grid_az - obs_az[:, None, None] + 180.0) % 360.0 - 180.0
    logL_az = -0.5 * np.sum((az_diff / sigma_az) ** 2, axis=0)

    logL_tdoa_all = np.empty((len(gc), len(gy), len(gx)))
    for k, c in enumerate(gc):
        t_pred = grid_dists / c
        misfit = np.zeros_like(XX)
        for p_idx, (i, j) in enumerate(pairs):
            dt_pred = t_pred[i] - t_pred[j]
            misfit += ((dt_pred - obs_tdoa[p_idx]) / sigma_tdoa) ** 2
        logL_tdoa_all[k] = -0.5 * misfit

    m1 = np.max(logL_tdoa_all)
    post_tdoa = np.sum(np.exp(logL_tdoa_all - m1), axis=0)
    post_tdoa /= np.max(post_tdoa)

    logL_both = logL_tdoa_all + logL_az[None, :, :]
    m2 = np.max(logL_both)
    post_both = np.sum(np.exp(logL_both - m2), axis=0)
    post_both /= np.max(post_both)

    idx1 = np.unravel_index(np.argmax(post_tdoa), post_tdoa.shape)
    idx2 = np.unravel_index(np.argmax(post_both), post_both.shape)
    est_tdoa = np.array([gx[idx1[1]], gy[idx1[0]]])
    est_both = np.array([gx[idx2[1]], gy[idx2[0]]])

    return {
        "gx": gx,
        "gy": gy,
        "post_tdoa": post_tdoa,
        "post_both": post_both,
        "true_src": true_src,
        "est_tdoa": est_tdoa,
        "est_both": est_both,
        "err_tdoa_m": float(np.linalg.norm(est_tdoa - true_src) * 1000.0),
        "err_both_m": float(np.linalg.norm(est_both - true_src) * 1000.0),
        "stations": stations,
    }
