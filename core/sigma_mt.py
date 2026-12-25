"""Method 5: SiGMA 6-Channel AE Full Moment Tensor Inversion (Ohtsu 1995 & Vavrycuk 2015)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def decompose_moment_tensor(M: np.ndarray) -> Dict[str, Any]:
    """Decompose symmetric 3x3 moment tensor into ISO/CLVD/DC, Ohtsu X, and Hudson (T, k)."""
    M_sym = 0.5 * (M + M.T)
    m0 = float(np.linalg.norm(M_sym, "fro") / np.sqrt(2.0))
    if m0 < 1e-15:
        return {
            "m0": 0.0,
            "M_norm": np.zeros((3, 3)),
            "eigvals": np.zeros(3),
            "eigvecs": np.eye(3),
            "pct_iso": 0.0,
            "pct_clvd": 0.0,
            "pct_dc": 0.0,
            "ohtsu_X": 0.0,
            "crack_type": "未知",
            "hudson_T": 0.0,
            "hudson_k": 0.0,
            "hudson_u": 0.0,
            "hudson_v": 0.0,
        }

    M_norm = M_sym / m0
    vals, vecs = np.linalg.eigh(M_norm)
    # Sort descending: l1 >= l2 >= l3
    order = np.argsort(vals)[::-1]
    l1, l2, l3 = vals[order]
    vecs = vecs[:, order]

    # Vavrycuk (2015) ISO / CLVD / DC decomposition
    m_iso = (l1 + l2 + l3) / 3.0
    m1, m2, m3 = l1 - m_iso, l2 - m_iso, l3 - m_iso
    max_eig = max(abs(l1), abs(l3)) + 1e-12
    pct_iso = float(100.0 * m_iso / max_eig)

    max_dev = max(abs(m1), abs(m3))
    eps = float(-m2 / max_dev) if max_dev > 1e-12 else 0.0
    pct_clvd = float(2.0 * eps * (100.0 - abs(pct_iso)))
    pct_dc = float(max(0.0, 100.0 - abs(pct_iso) - abs(pct_clvd)))

    # Ohtsu (1995) SiGMA shear ratio X (symmetric for opening and closing cracks)
    if abs(l1) >= abs(l3):
        e1, e2, e3 = l1 / max_eig, l2 / max_eig, l3 / max_eig
    else:
        e1, e2, e3 = -l3 / max_eig, -l2 / max_eig, -l1 / max_eig

    ohtsu_X = float(np.clip(e2 - e3, 0.0, 1.0) * 100.0)
    if ohtsu_X > 60.0:
        crack_type = "剪切裂纹 (Shear)"
    elif ohtsu_X >= 40.0:
        crack_type = "混合裂纹 (Mixed)"
    else:
        crack_type = "张拉/压缩裂纹 (Tensile/Implosive)"

    # Hudson (1989) source-type parameters (T, k) and diamond coordinates (u, v)
    k_val = float(m_iso / (abs(m_iso) + max_dev + 1e-12))
    T_val = float(-2.0 * m2 / max_dev) if max_dev > 1e-12 else 0.0
    T_val = float(np.clip(T_val, -1.0, 1.0))
    k_val = float(np.clip(k_val, -1.0, 1.0))
    u_val = float(T_val * (1.0 - abs(k_val)))
    v_val = k_val

    return {
        "m0": m0,
        "M_norm": M_norm,
        "eigvals": np.array([l1, l2, l3], dtype=np.float64),
        "eigvecs": vecs,
        "pct_iso": pct_iso,
        "pct_clvd": pct_clvd,
        "pct_dc": pct_dc,
        "ohtsu_X": ohtsu_X,
        "crack_type": crack_type,
        "hudson_T": T_val,
        "hudson_k": k_val,
        "hudson_u": u_val,
        "hudson_v": v_val,
    }


def forward_sigma_amplitudes(
    src: np.ndarray,
    sensors: np.ndarray,
    normals: np.ndarray,
    M: np.ndarray,
    use_face_normal: bool = True,
) -> np.ndarray:
    """Compute synthetic far-field P-wave first-motion amplitudes for a moment tensor M."""
    n_sta = sensors.shape[0]
    G = np.zeros((n_sta, 6), dtype=np.float64)
    for k in range(n_sta):
        r_vec = sensors[k] - src
        r = max(float(np.linalg.norm(r_vec)), 1e-3)
        g = r_vec / r
        if use_face_normal:
            c = float(np.dot(g, normals[k]))
            c = float(np.copysign(max(abs(c), 0.15), c if c != 0 else 1.0))
        else:
            c = 1.0
        scale = c / r
        G[k] = scale * np.array(
            [
                g[0] * g[0],
                g[1] * g[1],
                g[2] * g[2],
                2.0 * g[0] * g[1],
                2.0 * g[0] * g[2],
                2.0 * g[1] * g[2],
            ]
        )
    m_vec = np.array([M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[0, 2], M[1, 2]], dtype=np.float64)
    return G @ m_vec


def invert_sigma_single(
    src: np.ndarray,
    sensors: np.ndarray,
    normals: np.ndarray,
    first_amps: np.ndarray,
    mask: np.ndarray,
    reg: float = 1e-3,
    use_face_normal: bool = True,
) -> Dict[str, Any]:
    """Invert 6-channel P-wave first-motion amplitudes for the full 3x3 moment tensor."""
    valid = np.asarray(mask, dtype=bool) & np.isfinite(first_amps) & (np.abs(first_amps) > 0)
    if int(np.sum(valid)) < 6 or not np.all(np.isfinite(src)):
        return {"valid": False, "reason": "SiGMA full moment tensor requires 6 valid channels"}

    s_v = np.asarray(sensors[valid], dtype=np.float64)
    n_v = np.asarray(normals[valid], dtype=np.float64)
    b = np.asarray(first_amps[valid], dtype=np.float64)

    n_sta = len(b)
    G = np.zeros((n_sta, 6), dtype=np.float64)
    for k in range(n_sta):
        r_vec = s_v[k] - src
        r = max(float(np.linalg.norm(r_vec)), 1e-3)
        g = r_vec / r
        if use_face_normal:
            c = float(np.dot(g, n_v[k]))
            c = float(np.copysign(max(abs(c), 0.15), c if c != 0 else 1.0))
        else:
            c = 1.0
        scale = c / r
        G[k] = scale * np.array(
            [
                g[0] * g[0],
                g[1] * g[1],
                g[2] * g[2],
                2.0 * g[0] * g[1],
                2.0 * g[0] * g[2],
                2.0 * g[1] * g[2],
            ]
        )

    U, s_vals, Vt = np.linalg.svd(G, full_matrices=False)
    cond = float(s_vals[0] / max(s_vals[-1], 1e-15))
    lam = float(reg) * float(s_vals[0])
    s_inv = s_vals / (s_vals * s_vals + lam * lam)
    m_vec = Vt.T @ (s_inv * (U.T @ b))

    M = np.array(
        [
            [m_vec[0], m_vec[3], m_vec[4]],
            [m_vec[3], m_vec[1], m_vec[5]],
            [m_vec[4], m_vec[5], m_vec[2]],
        ],
        dtype=np.float64,
    )

    b_pred = G @ m_vec
    ss_res = float(np.sum((b - b_pred) ** 2))
    ss_tot = float(np.sum((b - np.mean(b)) ** 2)) + 1e-12
    r2 = float(max(0.0, 1.0 - ss_res / ss_tot))

    decomp = decompose_moment_tensor(M)
    decomp.update(
        {
            "valid": True,
            "M_raw": M,
            "cond": cond,
            "r2": r2,
            "amp_obs": b,
            "amp_pred": b_pred,
        }
    )
    return decomp


def invert_sigma_batch(
    locs: np.ndarray,
    sensors: np.ndarray,
    normals: np.ndarray,
    first_amps: np.ndarray,
    channel_mask: np.ndarray,
    reg: float = 1e-3,
    use_face_normal: bool = True,
) -> Dict[str, Any]:
    """Run SiGMA 6-channel full moment tensor inversion across all events."""
    n_ev = locs.shape[0]
    details: List[Dict[str, Any]] = []
    valid_arr = np.zeros(n_ev, dtype=bool)
    pct_iso = np.full(n_ev, np.nan)
    pct_clvd = np.full(n_ev, np.nan)
    pct_dc = np.full(n_ev, np.nan)
    ohtsu_X = np.full(n_ev, np.nan)
    hudson_T = np.full(n_ev, np.nan)
    hudson_k = np.full(n_ev, np.nan)
    hudson_u = np.full(n_ev, np.nan)
    hudson_v = np.full(n_ev, np.nan)
    conds = np.full(n_ev, np.nan)
    r2s = np.full(n_ev, np.nan)
    crack_types: List[str] = []

    for i in range(n_ev):
        res = invert_sigma_single(
            locs[i],
            sensors,
            normals,
            first_amps[i],
            channel_mask[i],
            reg=reg,
            use_face_normal=use_face_normal,
        )
        details.append(res)
        if res["valid"]:
            valid_arr[i] = True
            pct_iso[i] = res["pct_iso"]
            pct_clvd[i] = res["pct_clvd"]
            pct_dc[i] = res["pct_dc"]
            ohtsu_X[i] = res["ohtsu_X"]
            hudson_T[i] = res["hudson_T"]
            hudson_k[i] = res["hudson_k"]
            hudson_u[i] = res["hudson_u"]
            hudson_v[i] = res["hudson_v"]
            conds[i] = res["cond"]
            r2s[i] = res["r2"]
            crack_types.append(res["crack_type"])
        else:
            crack_types.append("未反演")

    return {
        "valid": valid_arr,
        "pct_iso": pct_iso,
        "pct_clvd": pct_clvd,
        "pct_dc": pct_dc,
        "ohtsu_X": ohtsu_X,
        "hudson_T": hudson_T,
        "hudson_k": hudson_k,
        "hudson_u": hudson_u,
        "hudson_v": hudson_v,
        "cond": conds,
        "r2": r2s,
        "crack_types": crack_types,
        "details": details,
    }
