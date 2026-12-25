"""Method 4: FOCMEC / HASH (SKHASH-style) P-wave Polarity Focal Mechanism Inversion."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def compute_takeoff_azimuth(
    src: np.ndarray,
    sensors: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ray azimuth (deg clockwise from +Y) and takeoff angle ih (deg from -Z)."""
    vec = np.asarray(sensors, dtype=np.float64) - np.asarray(src, dtype=np.float64)[None, :]
    r = np.maximum(np.linalg.norm(vec, axis=1), 1e-9)
    az_deg = np.degrees(np.arctan2(vec[:, 0], vec[:, 1])) % 360.0
    cos_ih = np.clip(-vec[:, 2] / r, -1.0, 1.0)
    ih_deg = np.degrees(np.arccos(cos_ih))
    return az_deg, ih_deg


def p_radiation_pattern(
    strike_deg: np.ndarray,
    dip_deg: np.ndarray,
    rake_deg: np.ndarray,
    az_deg: np.ndarray,
    ih_deg: np.ndarray,
) -> np.ndarray:
    """Aki & Richards (2002) Eq. 4.89 P-wave radiation pattern.

    Supports broadcasting: strike/dip/rake of shape (M, 1) and az/ih of shape (1, K)
    -> returns (M, K).
    """
    s = np.radians(strike_deg)
    d = np.radians(dip_deg)
    l = np.radians(rake_deg)
    az = np.radians(az_deg)
    ih = np.radians(ih_deg)

    phi = az - s
    sin_ih = np.sin(ih)
    cos_ih = np.cos(ih)
    sin_2ih = np.sin(2.0 * ih)

    term1 = np.cos(l) * np.sin(d) * (sin_ih**2) * np.sin(2.0 * phi)
    term2 = -np.cos(l) * np.cos(d) * sin_2ih * np.cos(phi)
    term3 = np.sin(l) * np.sin(2.0 * d) * (cos_ih**2 - (sin_ih**2) * (np.sin(phi) ** 2))
    term4 = np.sin(l) * np.cos(2.0 * d) * sin_2ih * np.sin(phi)
    return term1 + term2 + term3 + term4


def sdr_to_moment_tensor(strike_deg: float, dip_deg: float, rake_deg: float) -> np.ndarray:
    """Convert (strike, dip, rake) in NED (+Y=N, +X=E, -Z=D) to unit symmetric DC moment tensor."""
    s = np.radians(strike_deg)
    d = np.radians(dip_deg)
    l = np.radians(rake_deg)

    # Aki & Richards (1980) NED components: 1=N(+Y), 2=E(+X), 3=D(-Z)
    m_nn = -(np.sin(d) * np.cos(l) * np.sin(2 * s) + np.sin(2 * d) * np.sin(l) * np.sin(s) ** 2)
    m_ee = np.sin(d) * np.cos(l) * np.sin(2 * s) - np.sin(2 * d) * np.sin(l) * np.cos(s) ** 2
    m_dd = np.sin(2 * d) * np.sin(l)
    m_ne = np.sin(d) * np.cos(l) * np.cos(2 * s) + 0.5 * np.sin(2 * d) * np.sin(l) * np.sin(2 * s)
    m_nd = -(np.cos(d) * np.cos(l) * np.cos(s) + np.cos(2 * d) * np.sin(l) * np.sin(s))
    m_ed = -(np.cos(d) * np.cos(l) * np.sin(s) - np.cos(2 * d) * np.sin(l) * np.cos(s))

    M = np.array(
        [
            [m_nn, m_ne, m_nd],
            [m_ne, m_ee, m_ed],
            [m_nd, m_ed, m_dd],
        ],
        dtype=np.float64,
    )
    norm = np.linalg.norm(M, "fro") / np.sqrt(2.0)
    return M / max(norm, 1e-12)


def _normal_slip_to_sdr(n: np.ndarray, d: np.ndarray) -> Tuple[float, float, float]:
    """Convert fault normal n and slip vector d in NED coordinates to (strike, dip, rake) deg."""
    if n[2] > 0:
        n = -n
        d = -d
    dip = np.degrees(np.arccos(np.clip(-n[2], -1.0, 1.0)))
    strike = np.degrees(np.arctan2(-n[0], n[1])) % 360.0

    # Strike unit vector in NED: [cos(s), sin(s), 0]
    s_rad = np.radians(strike)
    s_vec = np.array([np.cos(s_rad), np.sin(s_rad), 0.0])
    # Up-dip unit vector in fault plane: cross(n, s_vec) -> wait: down-dip = cross(n, s_vec)
    # Use Aki & Richards: d = cos(rake)*s_vec - sin(rake)*down_dip
    down_dip = np.cross(s_vec, n)
    if down_dip[2] < 0:
        down_dip = -down_dip
    cos_r = float(np.dot(d, s_vec))
    sin_r = float(-np.dot(d, down_dip))
    rake = float(np.degrees(np.arctan2(sin_r, cos_r)))
    return float(strike), float(dip), float(rake)


def moment_tensor_to_sdr(M_ned: np.ndarray) -> Tuple[float, float, float]:
    """Extract best double-couple (strike, dip, rake) from a 3x3 NED moment tensor."""
    eigvals, eigvecs = np.linalg.eigh(M_ned)
    t_axis = eigvecs[:, 2]
    p_axis = eigvecs[:, 0]
    n = (t_axis + p_axis) / np.sqrt(2.0)
    d = (t_axis - p_axis) / np.sqrt(2.0)
    return _normal_slip_to_sdr(n, d)


def _build_sdr_grid(grid_step: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    strikes = np.arange(0, 360, grid_step, dtype=np.float64)
    dips = np.arange(5, 95, grid_step, dtype=np.float64)
    rakes = np.arange(-180, 180, grid_step, dtype=np.float64)
    S, D, R = np.meshgrid(strikes, dips, rakes, indexing="ij")
    return S.ravel(), D.ravel(), R.ravel()


def invert_focal_mechanism_hash(
    src: np.ndarray,
    sensors: np.ndarray,
    polarities: np.ndarray,
    mask: np.ndarray,
    max_misfit: int = 0,
    n_trials: int = 40,
    loc_err_mm: float = 3.0,
    grid_step: int = 10,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """FOCMEC/HASH-style P-wave first-motion focal mechanism grid search & uncertainty."""
    valid = np.asarray(mask, dtype=bool) & (np.asarray(polarities) != 0)
    k_valid = int(np.sum(valid))
    if k_valid < 4:
        return {"valid": False, "reason": "Fewer than 4 valid P-wave polarities"}

    s_valid = np.asarray(sensors[valid], dtype=np.float64)
    pol_obs = np.sign(np.asarray(polarities[valid], dtype=np.float64))
    az_0, ih_0 = compute_takeoff_azimuth(src, s_valid)

    S, D, R = _build_sdr_grid(grid_step=grid_step)
    rp_0 = p_radiation_pattern(
        S[:, None], D[:, None], R[:, None], az_0[None, :], ih_0[None, :]
    )
    misfits_0 = np.sum((np.sign(rp_0) * pol_obs[None, :]) < 0, axis=1)

    used_max_misfit = int(max_misfit)
    acc_idx = np.where(misfits_0 <= used_max_misfit)[0]
    while len(acc_idx) == 0 and used_max_misfit < k_valid:
        used_max_misfit += 1
        acc_idx = np.where(misfits_0 <= used_max_misfit)[0]

    # HASH-style Monte Carlo location perturbation trials
    rng = np.random.default_rng(rng_seed)
    all_acc_indices = [acc_idx]
    for _ in range(int(n_trials)):
        src_p = src + rng.normal(0.0, loc_err_mm, size=3)
        az_p, ih_p = compute_takeoff_azimuth(src_p, s_valid)
        rp_p = p_radiation_pattern(
            S[:, None], D[:, None], R[:, None], az_p[None, :], ih_p[None, :]
        )
        mf_p = np.sum((np.sign(rp_p) * pol_obs[None, :]) < 0, axis=1)
        idx_p = np.where(mf_p <= used_max_misfit)[0]
        if len(idx_p) > 0:
            all_acc_indices.append(idx_p)

    # Sample up to 400 acceptable solutions to compute average mechanism & uncertainty
    pooled = np.concatenate(all_acc_indices)
    if len(pooled) > 400:
        sample_idx = rng.choice(pooled, size=400, replace=False)
    else:
        sample_idx = pooled

    # Average unit moment tensors of acceptable solutions
    mts = np.array(
        [sdr_to_moment_tensor(S[idx], D[idx], R[idx]) for idx in sample_idx],
        dtype=np.float64,
    )
    m_avg = np.mean(mts, axis=0)
    pref_strike, pref_dip, pref_rake = moment_tensor_to_sdr(m_avg)

    # Angular uncertainty via Frobenius inner-product angle between each solution and preferred DC
    m_pref = sdr_to_moment_tensor(pref_strike, pref_dip, pref_rake)
    dots = np.clip(np.sum(mts * m_pref[None, :, :], axis=(1, 2)) / 2.0, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(np.abs(dots)))
    rms_uncert_deg = float(np.sqrt(np.mean(angles_deg**2)))

    # Station distribution ratio (STDR) at preferred mechanism
    rp_pref = p_radiation_pattern(
        np.array([[pref_strike]]),
        np.array([[pref_dip]]),
        np.array([[pref_rake]]),
        az_0[None, :],
        ih_0[None, :],
    )[0]
    stdr = float(np.mean(np.abs(rp_pref)))
    pref_misfit = int(np.sum((np.sign(rp_pref) * pol_obs) < 0))
    misfit_frac = pref_misfit / float(k_valid)

    # HASH-inspired quality grade
    if rms_uncert_deg <= 25.0 and misfit_frac <= 0.15 and stdr >= 0.45 and k_valid >= 8:
        grade = "A"
    elif rms_uncert_deg <= 35.0 and misfit_frac <= 0.20 and stdr >= 0.35:
        grade = "B"
    elif rms_uncert_deg <= 45.0 and misfit_frac <= 0.30:
        grade = "C"
    else:
        grade = "D"

    # Representative alternative nodal planes for visual uncertainty cloud
    alt_take = min(25, len(acc_idx))
    alt_sel = rng.choice(acc_idx, size=alt_take, replace=False) if len(acc_idx) > alt_take else acc_idx
    alt_planes = [(float(S[i]), float(D[i]), float(R[i])) for i in alt_sel]

    return {
        "valid": True,
        "strike": pref_strike,
        "dip": pref_dip,
        "rake": pref_rake,
        "n_valid_pol": k_valid,
        "n_acceptable": int(len(acc_idx)),
        "used_max_misfit": used_max_misfit,
        "pref_misfit": pref_misfit,
        "rms_uncert_deg": rms_uncert_deg,
        "stdr": stdr,
        "grade": grade,
        "az_deg": az_0,
        "ih_deg": ih_0,
        "pol_obs": pol_obs,
        "alt_planes": alt_planes,
    }


def generate_synthetic_16sta_benchmark(
    true_sdr: Tuple[float, float, float] = (35.0, 55.0, -40.0),
    seed: int = 7,
) -> Dict[str, Any]:
    """Generate a 16-station synthetic focal sphere benchmark for SKHASH/HASH verification."""
    rng = np.random.default_rng(seed)
    src = np.array([25.0, 50.0, 25.0], dtype=np.float64)

    # 16 well-distributed stations around the source
    azs = np.linspace(0, 337.5, 16) + rng.uniform(-5, 5, 16)
    ihs = np.array([25, 45, 65, 80, 30, 50, 70, 85, 20, 40, 60, 75, 35, 55, 68, 82], dtype=np.float64)
    r = 40.0
    sx = src[0] + r * np.sin(np.radians(ihs)) * np.sin(np.radians(azs))
    sy = src[1] + r * np.sin(np.radians(ihs)) * np.cos(np.radians(azs))
    sz = src[2] - r * np.cos(np.radians(ihs))
    sensors = np.column_stack([sx, sy, sz])

    az_true, ih_true = compute_takeoff_azimuth(src, sensors)
    rp = p_radiation_pattern(
        np.array([[true_sdr[0]]]),
        np.array([[true_sdr[1]]]),
        np.array([[true_sdr[2]]]),
        az_true[None, :],
        ih_true[None, :],
    )[0]
    pol = np.where(rp >= 0, 1, -1).astype(np.int8)
    mask = np.ones(16, dtype=bool)

    res = invert_focal_mechanism_hash(
        src, sensors, pol, mask, max_misfit=0, n_trials=40, loc_err_mm=1.5, grid_step=10, rng_seed=seed
    )
    res["true_sdr"] = true_sdr
    return res
