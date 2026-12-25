"""Parametric specimen geometry (Cuboid / Cylinder / Sphere), surface picking, and 4-item calibration diagnostics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.dta_parser import DEFAULT_SENSOR_IDS, DEFAULT_SENSOR_NORMALS, DEFAULT_SENSORS


def make_cuboid_geom(lx: float = 50.0, ly: float = 100.0, lz: float = 50.0) -> Dict[str, Any]:
    lx, ly, lz = float(lx), float(ly), float(lz)
    return {
        "shape": "cuboid",
        "lx": lx,
        "ly": ly,
        "lz": lz,
        "bounds": [[0.0, lx], [0.0, ly], [0.0, lz]],
        "label": f"长方体 {lx:g}×{ly:g}×{lz:g} mm",
        "short_size": f"{lx:g} × {ly:g} × {lz:g} mm",
    }


def make_cylinder_geom(diameter: float = 50.0, height: float = 100.0) -> Dict[str, Any]:
    d, h = float(diameter), float(height)
    r = 0.5 * d
    return {
        "shape": "cylinder",
        "diameter": d,
        "radius": r,
        "height": h,
        "bounds": [[-r, r], [-r, r], [0.0, h]],
        "label": f"圆柱体 Φ{d:g}×{h:g} mm",
        "short_size": f"Φ{d:g} × {h:g} mm",
    }


def make_sphere_geom(diameter: float = 50.0) -> Dict[str, Any]:
    d = float(diameter)
    r = 0.5 * d
    return {
        "shape": "sphere",
        "diameter": d,
        "radius": r,
        "bounds": [[-r, r], [-r, r], [-r, r]],
        "label": f"球体 Φ{d:g} mm",
        "short_size": f"Φ{d:g} mm",
    }


def geom_bounds_array(geom: Dict[str, Any]) -> np.ndarray:
    return np.asarray(geom["bounds"], dtype=np.float64)


def geom_center(geom: Dict[str, Any]) -> np.ndarray:
    b = geom_bounds_array(geom)
    return 0.5 * (b[:, 0] + b[:, 1])


def is_inside_specimen(pts: np.ndarray, geom: Optional[Dict[str, Any]], tol: float = 1e-6) -> np.ndarray:
    """Return boolean mask indicating whether each 3D point (N, 3) lies inside the specimen."""
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    if geom is None or geom.get("shape", "cuboid") == "cuboid":
        b = geom_bounds_array(geom) if geom is not None else np.array([[0, 50], [0, 100], [0, 50]], float)
        return (
            (p[:, 0] >= b[0, 0] - tol)
            & (p[:, 0] <= b[0, 1] + tol)
            & (p[:, 1] >= b[1, 0] - tol)
            & (p[:, 1] <= b[1, 1] + tol)
            & (p[:, 2] >= b[2, 0] - tol)
            & (p[:, 2] <= b[2, 1] + tol)
        )
    shape = geom["shape"]
    if shape == "cylinder":
        r = float(geom["radius"])
        h = float(geom["height"])
        r2 = p[:, 0] ** 2 + p[:, 1] ** 2
        return (r2 <= (r + tol) ** 2) & (p[:, 2] >= -tol) & (p[:, 2] <= h + tol)
    if shape == "sphere":
        r = float(geom["radius"])
        r2 = p[:, 0] ** 2 + p[:, 1] ** 2 + p[:, 2] ** 2
        return r2 <= (r + tol) ** 2
    return np.ones(len(p), dtype=bool)


def project_inside_specimen(pts: np.ndarray, geom: Optional[Dict[str, Any]]) -> np.ndarray:
    """Clamp/project 3D points (N, 3) cleanly inside the specimen domain."""
    p = np.asarray(pts, dtype=np.float64).copy()
    single = p.ndim == 1
    if single:
        p = p[None, :]
    if geom is None or geom.get("shape", "cuboid") == "cuboid":
        b = geom_bounds_array(geom) if geom is not None else np.array([[0, 50], [0, 100], [0, 50]], float)
        for ax in range(3):
            p[:, ax] = np.clip(p[:, ax], b[ax, 0], b[ax, 1])
    elif geom["shape"] == "cylinder":
        r_max = float(geom["radius"])
        h = float(geom["height"])
        p[:, 2] = np.clip(p[:, 2], 0.0, h)
        rad = np.hypot(p[:, 0], p[:, 1])
        over = rad > r_max
        if np.any(over):
            scale = r_max / np.maximum(rad[over], 1e-12)
            p[over, 0] *= scale
            p[over, 1] *= scale
    elif geom["shape"] == "sphere":
        r_max = float(geom["radius"])
        rad = np.linalg.norm(p, axis=1)
        over = rad > r_max
        if np.any(over):
            p[over] *= (r_max / np.maximum(rad[over], 1e-12))[:, None]
    return p[0] if single else p


def surface_normal_at_point(pt: np.ndarray, geom: Dict[str, Any]) -> np.ndarray:
    """Compute exact analytical outward unit normal at a point on/near the specimen surface."""
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    shape = geom["shape"]
    if shape == "cuboid":
        b = geom_bounds_array(geom)
        cands = [
            (abs(x - b[0, 0]), np.array([-1.0, 0.0, 0.0])),
            (abs(x - b[0, 1]), np.array([1.0, 0.0, 0.0])),
            (abs(y - b[1, 0]), np.array([0.0, -1.0, 0.0])),
            (abs(y - b[1, 1]), np.array([0.0, 1.0, 0.0])),
            (abs(z - b[2, 0]), np.array([0.0, 0.0, -1.0])),
            (abs(z - b[2, 1]), np.array([0.0, 0.0, 1.0])),
        ]
        cands.sort(key=lambda item: item[0])
        return cands[0][1]
    if shape == "cylinder":
        r_max = float(geom["radius"])
        h = float(geom["height"])
        rad = float(np.hypot(x, y))
        d_side = abs(rad - r_max)
        d_bot = abs(z)
        d_top = abs(z - h)
        if d_top <= d_side and d_top <= d_bot and rad <= r_max + 1.0:
            return np.array([0.0, 0.0, 1.0])
        if d_bot <= d_side and d_bot <= d_top and rad <= r_max + 1.0:
            return np.array([0.0, 0.0, -1.0])
        if rad > 1e-9:
            return np.array([x / rad, y / rad, 0.0])
        return np.array([1.0, 0.0, 0.0])
    # sphere
    rad = float(np.linalg.norm([x, y, z]))
    if rad > 1e-9:
        return np.array([x / rad, y / rad, z / rad])
    return np.array([0.0, 0.0, 1.0])


def compute_normals_for_sensors(sensors: np.ndarray, geom: Dict[str, Any]) -> np.ndarray:
    return np.vstack([surface_normal_at_point(pt, geom) for pt in sensors])


def surface_distance(pt: np.ndarray, geom: Dict[str, Any]) -> float:
    """Compute shortest unsigned distance (mm) from a 3D point to the outer surface of the specimen."""
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    shape = geom["shape"]
    if shape == "cuboid":
        b = geom_bounds_array(geom)
        inside = (
            b[0, 0] <= x <= b[0, 1]
            and b[1, 0] <= y <= b[1, 1]
            and b[2, 0] <= z <= b[2, 1]
        )
        if inside:
            return float(
                min(
                    x - b[0, 0],
                    b[0, 1] - x,
                    y - b[1, 0],
                    b[1, 1] - y,
                    z - b[2, 0],
                    b[2, 1] - z,
                )
            )
        cx = np.clip(x, b[0, 0], b[0, 1])
        cy = np.clip(y, b[1, 0], b[1, 1])
        cz = np.clip(z, b[2, 0], b[2, 1])
        return float(np.linalg.norm([x - cx, y - cy, z - cz]))
    if shape == "cylinder":
        r_max = float(geom["radius"])
        h = float(geom["height"])
        rad = float(np.hypot(x, y))
        if rad <= r_max and 0.0 <= z <= h:
            return float(min(r_max - rad, z, h - z))
        dr = max(0.0, rad - r_max)
        dz = 0.0 if 0.0 <= z <= h else (0.0 - z if z < 0.0 else z - h)
        return float(np.hypot(dr, dz))
    # sphere
    r_max = float(geom["radius"])
    return float(abs(np.linalg.norm([x, y, z]) - r_max))


def get_faces_for_geom(geom: Dict[str, Any]) -> List[str]:
    shape = geom["shape"]
    if shape == "cuboid":
        return [
            "X=0 (左面)",
            "X=Lx (右面)",
            "Y=0 (前面)",
            "Y=Ly (后面)",
            "Z=0 (底面)",
            "Z=Lz (顶面)",
        ]
    if shape == "cylinder":
        return ["侧面展开 (θ, Z)", "顶面 (Z=H)", "底面 (Z=0)"]
    return ["球面 (方位角 φ, 仰角 θ)"]


def get_face_uv_meta(geom: Dict[str, Any], face: str) -> Dict[str, Any]:
    """Return 2D surface coordinate axis labels and ranges for a given specimen face."""
    shape = geom["shape"]
    if shape == "cuboid":
        lx, ly, lz = float(geom["lx"]), float(geom["ly"]), float(geom["lz"])
        if face.startswith("X="):
            return {"u_label": "Y (mm)", "v_label": "Z (mm)", "u_range": (0.0, ly), "v_range": (0.0, lz), "is_circle": False}
        if face.startswith("Y="):
            return {"u_label": "X (mm)", "v_label": "Z (mm)", "u_range": (0.0, lx), "v_range": (0.0, lz), "is_circle": False}
        return {"u_label": "X (mm)", "v_label": "Y (mm)", "u_range": (0.0, lx), "v_range": (0.0, ly), "is_circle": False}
    if shape == "cylinder":
        r = float(geom["radius"])
        h = float(geom["height"])
        if "侧面" in face:
            return {"u_label": "周向角 θ (°)", "v_label": "高度 Z (mm)", "u_range": (0.0, 360.0), "v_range": (0.0, h), "is_circle": False}
        return {"u_label": "X (mm)", "v_label": "Y (mm)", "u_range": (-r, r), "v_range": (-r, r), "is_circle": True, "radius": r}
    return {"u_label": "方位角 φ (°)", "v_label": "仰角 θ (°)", "u_range": (0.0, 360.0), "v_range": (-85.0, 85.0), "is_circle": False}


def surface_uv_to_xyz_normal(
    geom: Dict[str, Any], face: str, u: float, v: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Map 2D surface coordinates (u, v) on the selected face to exact 3D (x, y, z) and outward normal."""
    u, v = float(u), float(v)
    shape = geom["shape"]
    if shape == "cuboid":
        lx, ly, lz = float(geom["lx"]), float(geom["ly"]), float(geom["lz"])
        if face.startswith("X=0"):
            return np.array([0.0, np.clip(u, 0, ly), np.clip(v, 0, lz)]), np.array([-1.0, 0.0, 0.0])
        if face.startswith("X=Lx"):
            return np.array([lx, np.clip(u, 0, ly), np.clip(v, 0, lz)]), np.array([1.0, 0.0, 0.0])
        if face.startswith("Y=0"):
            return np.array([np.clip(u, 0, lx), 0.0, np.clip(v, 0, lz)]), np.array([0.0, -1.0, 0.0])
        if face.startswith("Y=Ly"):
            return np.array([np.clip(u, 0, lx), ly, np.clip(v, 0, lz)]), np.array([0.0, 1.0, 0.0])
        if face.startswith("Z=0"):
            return np.array([np.clip(u, 0, lx), np.clip(v, 0, ly), 0.0]), np.array([0.0, 0.0, -1.0])
        return np.array([np.clip(u, 0, lx), np.clip(v, 0, ly), lz]), np.array([0.0, 0.0, 1.0])

    if shape == "cylinder":
        r = float(geom["radius"])
        h = float(geom["height"])
        if "侧面" in face:
            rad_th = np.radians(u)
            c, s = float(np.cos(rad_th)), float(np.sin(rad_th))
            return np.array([r * c, r * s, np.clip(v, 0.0, h)]), np.array([c, s, 0.0])
        rr = float(np.hypot(u, v))
        if rr > r and rr > 1e-12:
            u, v = u * (r / rr), v * (r / rr)
        if "顶面" in face:
            return np.array([u, v, h]), np.array([0.0, 0.0, 1.0])
        return np.array([u, v, 0.0]), np.array([0.0, 0.0, -1.0])

    # sphere
    r = float(geom["radius"])
    phi = np.radians(u)
    elev = np.radians(np.clip(v, -89.0, 89.0))
    nx = float(np.cos(elev) * np.cos(phi))
    ny = float(np.cos(elev) * np.sin(phi))
    nz = float(np.sin(elev))
    n = np.array([nx, ny, nz], dtype=np.float64)
    return r * n, n


def xyz_to_face_uv(pt: np.ndarray, geom: Dict[str, Any], face: str, tol: float = 1.5) -> Optional[Tuple[float, float]]:
    """Project a 3D sensor coordinate back to (u, v) if it lies on the specified face."""
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    shape = geom["shape"]
    if shape == "cuboid":
        lx, ly, lz = float(geom["lx"]), float(geom["ly"]), float(geom["lz"])
        if face.startswith("X=0") and abs(x) <= tol:
            return y, z
        if face.startswith("X=Lx") and abs(x - lx) <= tol:
            return y, z
        if face.startswith("Y=0") and abs(y) <= tol:
            return x, z
        if face.startswith("Y=Ly") and abs(y - ly) <= tol:
            return x, z
        if face.startswith("Z=0") and abs(z) <= tol:
            return x, y
        if face.startswith("Z=Lz") and abs(z - lz) <= tol:
            return x, y
        return None
    if shape == "cylinder":
        r = float(geom["radius"])
        h = float(geom["height"])
        rad = float(np.hypot(x, y))
        if "侧面" in face and abs(rad - r) <= tol:
            th = float(np.degrees(np.arctan2(y, x)) % 360.0)
            return th, z
        if "顶面" in face and abs(z - h) <= tol:
            return x, y
        if "底面" in face and abs(z) <= tol:
            return x, y
        return None
    # sphere
    r = float(geom["radius"])
    rad = float(np.linalg.norm([x, y, z]))
    if abs(rad - r) <= tol and rad > 1e-9:
        phi = float(np.degrees(np.arctan2(y, x)) % 360.0)
        elev = float(np.degrees(np.arcsin(np.clip(z / rad, -1.0, 1.0))))
        return phi, elev
    return None


def default_sensors_for_geom(geom: Dict[str, Any]) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Generate sensible default 6-channel AE sensor coordinates and normals for a specimen geometry."""
    ids = list(DEFAULT_SENSOR_IDS)
    shape = geom["shape"]
    if shape == "cuboid":
        lx, ly, lz = float(geom["lx"]), float(geom["ly"]), float(geom["lz"])
        if abs(lx - 50.0) < 1e-6 and abs(ly - 100.0) < 1e-6 and abs(lz - 50.0) < 1e-6:
            return ids, DEFAULT_SENSORS.copy(), DEFAULT_SENSOR_NORMALS.copy()
        scaled = DEFAULT_SENSORS.copy()
        scaled[:, 0] *= lx / 50.0
        scaled[:, 1] *= ly / 100.0
        scaled[:, 2] *= lz / 50.0
        return ids, scaled, DEFAULT_SENSOR_NORMALS.copy()

    if shape == "cylinder":
        r = float(geom["radius"])
        h = float(geom["height"])
        # 6-sensor spiral layout: 3 at 0.25H (0, 120, 240 deg) and 3 at 0.75H (60, 180, 300 deg)
        specs = [
            (0.0, 0.25 * h),
            (120.0, 0.25 * h),
            (240.0, 0.25 * h),
            (60.0, 0.75 * h),
            (180.0, 0.75 * h),
            (300.0, 0.75 * h),
        ]
        coords = []
        normals = []
        for deg, zv in specs:
            c, s = float(np.cos(np.radians(deg))), float(np.sin(np.radians(deg)))
            coords.append([r * c, r * s, zv])
            normals.append([c, s, 0.0])
        return ids, np.asarray(coords, dtype=np.float64), np.asarray(normals, dtype=np.float64)

    # sphere: 6 sensors alternating +/-35 deg elevation every 60 deg azimuth
    r = float(geom["radius"])
    coords = []
    normals = []
    for k in range(6):
        phi = np.radians(k * 60.0)
        elev = np.radians(35.0 if k % 2 == 0 else -35.0)
        n = np.array([np.cos(elev) * np.cos(phi), np.cos(elev) * np.sin(phi), np.sin(elev)], dtype=np.float64)
        coords.append(r * n)
        normals.append(n)
    return ids, np.asarray(coords, dtype=np.float64), np.asarray(normals, dtype=np.float64)


# ======================== 4 Calibration Diagnostics (调检) ========================

def check_surface_snapping(
    sensors: np.ndarray,
    sensor_ids: Sequence[str],
    geom: Dict[str, Any],
    tol_mm: float = 0.5,
) -> List[Dict[str, Any]]:
    """Diagnostic 1: verify every calibrated sensor sits tightly on the outer specimen surface."""
    rows = []
    for sid, pt in zip(sensor_ids, sensors):
        dist = surface_distance(pt, geom)
        ok = dist <= tol_mm
        rows.append(
            {
                "传感器": str(sid),
                "坐标 (mm)": f"({pt[0]:.1f}, {pt[1]:.1f}, {pt[2]:.1f})",
                "距表面误差 (mm)": round(dist, 2),
                "贴面状态": "✅ 贴合" if ok else "⚠️ 偏离表面",
                "ok": ok,
            }
        )
    return rows


def check_array_geometry(
    sensors: np.ndarray,
    normals: np.ndarray,
    geom: Dict[str, Any],
) -> Dict[str, Any]:
    """Diagnostic 2: evaluate 3D coplanarity, center GDOP, and SiGMA matrix condition number."""
    pts = np.asarray(sensors, dtype=np.float64)
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(centered, full_matrices=False)
    coplanarity = float(s_vals[-1] / max(s_vals[0], 1e-9)) if len(s_vals) >= 3 else 0.0

    # Check duplicate sensors
    min_pair_dist = float("inf")
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            if d < min_pair_dist:
                min_pair_dist = d

    # Center 3D GDOP: A = [unit_ray_k, 1]
    ctr = geom_center(geom)
    vecs = ctr[None, :] - pts
    dists = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    A = np.hstack([vecs / dists, np.ones((len(pts), 1), dtype=np.float64)])
    ata = A.T @ A
    try:
        gdop = float(np.sqrt(np.trace(np.linalg.pinv(ata))))
    except np.linalg.LinAlgError:
        gdop = float("inf")

    # Center SiGMA 6x6 condition number
    G = np.zeros((len(pts), 6), dtype=np.float64)
    for k in range(len(pts)):
        r_vec = pts[k] - ctr
        r = max(float(np.linalg.norm(r_vec)), 1e-3)
        g = r_vec / r
        c = float(np.dot(g, normals[k]))
        c = float(np.copysign(max(abs(c), 0.15), c if c != 0 else 1.0))
        G[k] = (c / r) * np.array(
            [g[0] ** 2, g[1] ** 2, g[2] ** 2, 2 * g[0] * g[1], 2 * g[0] * g[2], 2 * g[1] * g[2]]
        )
    sg = np.linalg.svd(G, compute_uv=False)
    sigma_cond = float(sg[0] / max(sg[-1], 1e-12)) if len(sg) == 6 else float("inf")

    if min_pair_dist < 2.0:
        rating = "警告：存在重合传感器"
        level = "error"
    elif coplanarity < 0.12 or gdop > 8.0:
        rating = "警告：接近共面或垂直约束偏弱"
        level = "warning"
    elif gdop <= 4.5 and coplanarity >= 0.20:
        rating = "优良：立体包络均衡，适合 3D 定位与 SiGMA"
        level = "success"
    else:
        rating = "良好：可用于 3D 定位与反演"
        level = "info"

    return {
        "coplanarity_ratio": coplanarity,
        "gdop": gdop,
        "sigma_cond": sigma_cond,
        "min_pair_dist_mm": min_pair_dist,
        "rating": rating,
        "level": level,
    }


def check_channel_residuals(
    arrivals_us: np.ndarray,
    channel_mask: np.ndarray,
    sensors: np.ndarray,
    sensor_ids: Sequence[str],
    geom: Dict[str, Any],
    vp: float = 1.5,
    max_events: int = 25,
) -> Dict[str, Any]:
    """Diagnostic 3: audit per-channel mean arrival residual across events to flag swapped/wrong channels."""
    from core.bayesian_loc import bayesian_localize_3d, precompute_grid

    bounds = geom_bounds_array(geom)
    grid = precompute_grid(bounds, sensors, dx=4.0, geom=geom)

    n_ev = arrivals_us.shape[0]
    n_ch = sensors.shape[0]
    res_per_ch: List[List[float]] = [[] for _ in range(n_ch)]
    checked = 0

    for i in range(n_ev):
        if checked >= max_events:
            break
        valid = channel_mask[i] & np.isfinite(arrivals_us[i])
        if int(np.sum(valid)) < 4:
            continue
        res = bayesian_localize_3d(
            arrivals_us[i],
            channel_mask[i],
            sensors,
            bounds,
            vp_range=(max(0.7, vp - 0.5), min(3.8, vp + 0.8)),
            n_vp=11,
            sigma_t=2.0,
            dx=4.0,
            grid_cache=grid,
            geom=geom,
        )
        if not res["valid"]:
            continue
        x_m = res["x_map"]
        v_m = res["vp_map"]
        pred = np.linalg.norm(sensors[valid] - x_m[None, :], axis=1) / v_m
        obs = arrivals_us[i, valid]
        r_vec = (obs - pred) - np.mean(obs - pred)
        for ch_idx, r_val in zip(np.where(valid)[0], r_vec):
            res_per_ch[int(ch_idx)].append(abs(float(r_val)))
        checked += 1

    mean_abs = np.array(
        [float(np.mean(lst)) if lst else np.nan for lst in res_per_ch], dtype=np.float64
    )
    finite = mean_abs[np.isfinite(mean_abs)]
    med = float(np.median(finite)) if len(finite) > 0 else 0.0
    thresh = max(4.0, 2.0 * med)

    rows = []
    flagged = []
    for c in range(n_ch):
        val = mean_abs[c]
        if not np.isfinite(val):
            status = "无数据"
        elif val > thresh:
            status = "⚠️ 疑似坐标有误或接反"
            flagged.append(str(sensor_ids[c]))
        else:
            status = "✅ 正常"
        rows.append(
            {
                "通道": str(sensor_ids[c]),
                "参与事件数": len(res_per_ch[c]),
                "平均绝对残差 (µs)": round(val, 2) if np.isfinite(val) else np.nan,
                "诊断结论": status,
            }
        )

    return {
        "rows": rows,
        "checked_events": checked,
        "median_res_us": med,
        "threshold_us": thresh,
        "flagged_channels": flagged,
    }


def verify_known_source(
    known_xyz: np.ndarray,
    arrivals_us_ev: np.ndarray,
    mask_ev: np.ndarray,
    sensors: np.ndarray,
    geom: Dict[str, Any],
    vp: float = 1.5,
) -> Dict[str, Any]:
    """Diagnostic 4: pencil-lead break (断铅标定) accuracy check against a known 3D coordinate."""
    from core.nonlinloc_octree import nonlinloc_octree_single

    bounds = geom_bounds_array(geom)
    res = nonlinloc_octree_single(
        arrivals_us_ev,
        mask_ev,
        sensors,
        bounds,
        vp=vp,
        sigma_t=2.0,
        likelihood="edt",
        n_subdiv=450,
        geom=geom,
    )
    if not res["valid"]:
        return {"valid": False, "reason": res.get("reason", "定位失败")}
    est = res["x_ml"]
    known = np.asarray(known_xyz, dtype=np.float64)
    diff = est - known
    err = float(np.linalg.norm(diff))
    return {
        "valid": True,
        "est_xyz": est,
        "known_xyz": known,
        "diff_xyz": diff,
        "err_mm": err,
        "rms_us": res["rms_us"],
    }
