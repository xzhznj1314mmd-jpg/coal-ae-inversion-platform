"""Method 3: HypoDD / relocDD-py Style Double-Difference Relative Relocation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from core.signal_processing import compute_wcc_dt
from core.specimen_geometry import project_inside_specimen


def build_dd_pairs(
    init_locs: np.ndarray,
    arrivals_us: np.ndarray,
    channel_mask: np.ndarray,
    waveforms: Optional[np.ndarray] = None,
    k_picks: Optional[np.ndarray] = None,
    fs: float = 1_000_000.0,
    max_sep: float = 30.0,
    min_links: int = 4,
    max_neighbors: int = 12,
    use_wcc: bool = True,
    cc_min: float = 0.60,
) -> Dict[str, Any]:
    """Build catalog and waveform cross-correlation (WCC) double-difference observations."""
    n_ev = init_locs.shape[0]
    valid_ev = np.all(np.isfinite(init_locs), axis=1)

    obs_list: List[Tuple[int, int, int, float, float, bool]] = []
    pair_set = set()
    n_cat = 0
    n_cc = 0

    for i in range(n_ev):
        if not valid_ev[i]:
            continue
        # Find nearest neighbors within max_sep
        dists = np.linalg.norm(init_locs - init_locs[i : i + 1], axis=1)
        dists[~valid_ev] = np.inf
        dists[: i + 1] = np.inf
        nbrs = np.where(dists <= max_sep)[0]
        if len(nbrs) == 0:
            continue
        if len(nbrs) > max_neighbors:
            nbrs = nbrs[np.argsort(dists[nbrs])[:max_neighbors]]

        for j in nbrs:
            common = (
                channel_mask[i]
                & channel_mask[j]
                & np.isfinite(arrivals_us[i])
                & np.isfinite(arrivals_us[j])
            )
            chs = np.where(common)[0]
            if len(chs) < min_links:
                continue

            pair_set.add((int(i), int(j)))
            for ch in chs:
                dt_cat = float(arrivals_us[i, ch] - arrivals_us[j, ch])
                obs_list.append((int(i), int(j), int(ch), dt_cat, 1.0, False))
                n_cat += 1

                if use_wcc and waveforms is not None and k_picks is not None:
                    lag_us, cc = compute_wcc_dt(
                        waveforms[i, ch],
                        int(k_picks[i, ch]),
                        waveforms[j, ch],
                        int(k_picks[j, ch]),
                        fs=fs,
                    )
                    if cc >= cc_min:
                        dt_cc = dt_cat + lag_us
                        w_cc = float(2.0 * (cc * cc))
                        obs_list.append((int(i), int(j), int(ch), dt_cc, w_cc, True))
                        n_cc += 1

    return {
        "obs": obs_list,
        "n_pairs": len(pair_set),
        "n_cat_obs": n_cat,
        "n_cc_obs": n_cc,
    }


def hypodd_relocate(
    init_locs: np.ndarray,
    arrivals_us: np.ndarray,
    channel_mask: np.ndarray,
    sensors: np.ndarray,
    bounds: np.ndarray,
    vp: float = 1.6,
    waveforms: Optional[np.ndarray] = None,
    k_picks: Optional[np.ndarray] = None,
    fs: float = 1_000_000.0,
    max_sep: float = 30.0,
    min_links: int = 4,
    use_wcc: bool = True,
    cc_min: float = 0.60,
    n_iter: int = 6,
    damp: float = 1.5,
    geom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run iterative sparse damped-LSQR Double-Difference relocation (Waldhauser & Ellsworth 2000)."""
    locs = np.asarray(init_locs, dtype=np.float64).copy()
    n_ev = locs.shape[0]
    t0 = np.zeros(n_ev, dtype=np.float64)

    pair_data = build_dd_pairs(
        locs,
        arrivals_us,
        channel_mask,
        waveforms=waveforms,
        k_picks=k_picks,
        fs=fs,
        max_sep=max_sep,
        min_links=min_links,
        use_wcc=use_wcc,
        cc_min=cc_min,
    )
    obs = pair_data["obs"]
    if len(obs) < 8:
        return {
            "valid": False,
            "reason": "Too few double-difference event pairs (try increasing max_sep or lowering min_links).",
            "reloc_locs": locs,
            "shifts": np.zeros_like(locs),
            "dd_rms_init": np.nan,
            "dd_rms_final": np.nan,
            "dd_rms_history": [],
            "n_pairs": pair_data["n_pairs"],
            "n_cat_obs": pair_data["n_cat_obs"],
            "n_cc_obs": pair_data["n_cc_obs"],
            "relocated_mask": np.zeros(n_ev, dtype=bool),
        }

    ev_i = np.array([o[0] for o in obs], dtype=np.int32)
    ev_j = np.array([o[1] for o in obs], dtype=np.int32)
    ch_k = np.array([o[2] for o in obs], dtype=np.int32)
    dt_obs = np.array([o[3] for o in obs], dtype=np.float64)
    w_base = np.array([o[4] for o in obs], dtype=np.float64)

    # Active events participating in at least one DD pair
    active_ids = np.unique(np.concatenate([ev_i, ev_j]))
    id_to_col = {int(eid): idx for idx, eid in enumerate(active_ids)}
    n_act = len(active_ids)
    col_i = np.array([id_to_col[int(e)] for e in ev_i], dtype=np.int32)
    col_j = np.array([id_to_col[int(e)] for e in ev_j], dtype=np.int32)

    # Initialize relative t0 from initial locations to get accurate initial DD residuals
    for eid in active_ids:
        valid_c = channel_mask[eid] & np.isfinite(arrivals_us[eid])
        if np.any(valid_c):
            pred = np.linalg.norm(locs[eid : eid + 1] - sensors[valid_c], axis=1) / vp
            t0[eid] = float(np.mean(arrivals_us[eid, valid_c] - pred))

    def _compute_residuals(cur_locs: np.ndarray, cur_t0: np.ndarray) -> np.ndarray:
        r_i = np.linalg.norm(cur_locs[ev_i] - sensors[ch_k], axis=1)
        r_j = np.linalg.norm(cur_locs[ev_j] - sensors[ch_k], axis=1)
        dt_pred = (r_i - r_j) / vp + (cur_t0[ev_i] - cur_t0[ev_j])
        return dt_obs - dt_pred

    res0 = _compute_residuals(locs, t0)
    dd_rms_init = float(np.sqrt(np.mean(res0 * res0)))
    rms_history = [dd_rms_init]

    n_obs = len(obs)
    n_cols = 4 * n_act

    for it in range(int(n_iter)):
        res = _compute_residuals(locs, t0)
        # Huber-style reweighting after first iteration
        if it == 0:
            w_rob = np.ones(n_obs, dtype=np.float64)
        else:
            mad = float(np.median(np.abs(res))) * 1.4826 + 1e-3
            cut = max(2.5 * mad, 1.5)
            w_rob = np.where(np.abs(res) <= cut, 1.0, cut / (np.abs(res) + 1e-12))

        w = np.sqrt(w_base * w_rob)

        vec_i = locs[ev_i] - sensors[ch_k]
        vec_j = locs[ev_j] - sensors[ch_k]
        ri = np.maximum(np.linalg.norm(vec_i, axis=1, keepdims=True), 1e-3)
        rj = np.maximum(np.linalg.norm(vec_j, axis=1, keepdims=True), 1e-3)
        grad_i = vec_i / (vp * ri)
        grad_j = -vec_j / (vp * rj)

        rows_list = []
        cols_list = []
        vals_list = []
        row_idx = np.arange(n_obs, dtype=np.int32)

        for d_ax in range(3):
            rows_list.append(row_idx)
            cols_list.append(4 * col_i + d_ax)
            vals_list.append(w * grad_i[:, d_ax])

            rows_list.append(row_idx)
            cols_list.append(4 * col_j + d_ax)
            vals_list.append(w * grad_j[:, d_ax])

        # dt0_i and dt0_j
        rows_list.append(row_idx)
        cols_list.append(4 * col_i + 3)
        vals_list.append(w * 1.0)

        rows_list.append(row_idx)
        cols_list.append(4 * col_j + 3)
        vals_list.append(w * (-1.0))

        # Centroid-zero regularization rows (sum dx = 0, sum dy = 0, sum dz = 0, sum dt0 = 0)
        c_weight = 0.5
        for comp in range(4):
            rows_list.append(np.full(n_act, n_obs + comp, dtype=np.int32))
            cols_list.append(4 * np.arange(n_act, dtype=np.int32) + comp)
            vals_list.append(np.full(n_act, c_weight, dtype=np.float64))

        all_rows = np.concatenate(rows_list)
        all_cols = np.concatenate(cols_list)
        all_vals = np.concatenate(vals_list)
        G = csr_matrix((all_vals, (all_rows, all_cols)), shape=(n_obs + 4, n_cols))

        rhs = np.concatenate([w * res, np.zeros(4, dtype=np.float64)])
        sol = lsqr(G, rhs, damp=float(damp), iter_lim=300)[0]

        dm = sol.reshape(n_act, 4)
        # Step-size limit per iteration for stability (max 4 mm spatial step)
        step_norm = np.linalg.norm(dm[:, :3], axis=1, keepdims=True)
        scale = np.minimum(1.0, 4.0 / np.maximum(step_norm, 1e-12))
        dm[:, :3] *= scale

        locs[active_ids] += dm[:, :3]
        t0[active_ids] += dm[:, 3]

        # Project cleanly inside specimen domain (cuboid / cylinder / sphere)
        if geom is not None:
            locs[active_ids] = project_inside_specimen(locs[active_ids], geom)
        else:
            for ax in range(3):
                locs[active_ids, ax] = np.clip(
                    locs[active_ids, ax], bounds[ax, 0], bounds[ax, 1]
                )

        res_new = _compute_residuals(locs, t0)
        rms_history.append(float(np.sqrt(np.mean(res_new * res_new))))

    relocated_mask = np.zeros(n_ev, dtype=bool)
    relocated_mask[active_ids] = True
    shifts = locs - init_locs

    return {
        "valid": True,
        "reloc_locs": locs,
        "shifts": shifts,
        "dd_rms_init": dd_rms_init,
        "dd_rms_final": rms_history[-1],
        "dd_rms_history": rms_history,
        "n_pairs": pair_data["n_pairs"],
        "n_cat_obs": pair_data["n_cat_obs"],
        "n_cc_obs": pair_data["n_cc_obs"],
        "relocated_mask": relocated_mask,
    }
