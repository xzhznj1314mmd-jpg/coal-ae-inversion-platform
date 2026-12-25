"""Plotly 3D/waveform visualizers and Matplotlib beachball / Hudson source-type plots."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.focal_polarity import p_radiation_pattern
from core.specimen_geometry import get_face_uv_meta, xyz_to_face_uv

# Academic font stack: English/digits in Times New Roman, Chinese in SimHei (with Linux cloud fallbacks)
FONT_STACK = '"Times New Roman", "Liberation Serif", "SimHei", "WenQuanYi Zen Hei", sans-serif'

_installed_fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
_mpl_fonts = [
    f for f in ["Times New Roman", "Liberation Serif", "SimHei", "WenQuanYi Zen Hei", "DejaVu Sans"]
    if f in _installed_fonts
] or ["DejaVu Sans"]
plt.rcParams["font.family"] = _mpl_fonts
plt.rcParams["font.sans-serif"] = _mpl_fonts
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

CRACK_COLORS = {
    "剪切裂纹 (Shear)": "#1f77b4",
    "混合裂纹 (Mixed)": "#ff7f0e",
    "张拉/压缩裂纹 (Tensile/Implosive)": "#d62728",
    "未反演": "#7f7f7f",
}


def _specimen_wireframe_traces(
    bounds: np.ndarray, geom: Optional[Dict[str, Any]] = None
) -> List[Any]:
    shape = geom["shape"] if geom is not None else "cuboid"
    if shape == "cylinder":
        r = float(geom["radius"])
        h = float(geom["height"])
        label = f"试样边界 ({geom.get('label', f'Φ{2*r:g}×{h:g} mm')})"
        theta = np.linspace(0.0, 2.0 * np.pi, 49)
        cx, cy = r * np.cos(theta), r * np.sin(theta)
        traces: List[Any] = [
            go.Scatter3d(
                x=cx, y=cy, z=np.zeros_like(theta),
                mode="lines", line=dict(color="#334155", width=3),
                name=label, showlegend=True, hoverinfo="skip",
            ),
            go.Scatter3d(
                x=cx, y=cy, z=np.full_like(theta, h),
                mode="lines", line=dict(color="#334155", width=3),
                showlegend=False, hoverinfo="skip",
            ),
        ]
        # 8 vertical generator lines
        gx_l, gy_l, gz_l = [], [], []
        for ang in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
            vx, vy = r * np.cos(ang), r * np.sin(ang)
            gx_l.extend([vx, vx, None])
            gy_l.extend([vy, vy, None])
            gz_l.extend([0.0, h, None])
        traces.append(
            go.Scatter3d(
                x=gx_l, y=gy_l, z=gz_l,
                mode="lines", line=dict(color="#64748b", width=1.8),
                showlegend=False, hoverinfo="skip",
            )
        )
        # Subtle translucent cylinder side mesh
        th_m = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
        n_t = len(th_m)
        mx = np.concatenate([r * np.cos(th_m), r * np.cos(th_m)])
        my = np.concatenate([r * np.sin(th_m), r * np.sin(th_m)])
        mz = np.concatenate([np.zeros(n_t), np.full(n_t, h)])
        ti, tj, tk = [], [], []
        for k in range(n_t):
            kn = (k + 1) % n_t
            ti.extend([k, kn])
            tj.extend([kn, n_t + kn])
            tk.extend([n_t + k, n_t + k])
        traces.append(
            go.Mesh3d(
                x=mx, y=my, z=mz, i=ti, j=tj, k=tk,
                color="#94a3b8", opacity=0.08, showlegend=False, hoverinfo="skip",
            )
        )
        return traces

    if shape == "sphere":
        r = float(geom["radius"])
        label = f"试样边界 ({geom.get('label', f'Φ{2*r:g} mm')})"
        ang = np.linspace(0.0, 2.0 * np.pi, 55)
        ca, sa = r * np.cos(ang), r * np.sin(ang)
        z0 = np.zeros_like(ang)
        traces = [
            go.Scatter3d(
                x=ca, y=sa, z=z0,
                mode="lines", line=dict(color="#334155", width=2.8),
                name=label, showlegend=True, hoverinfo="skip",
            ),
            go.Scatter3d(
                x=ca, y=z0, z=sa,
                mode="lines", line=dict(color="#64748b", width=2.0),
                showlegend=False, hoverinfo="skip",
            ),
            go.Scatter3d(
                x=z0, y=ca, z=sa,
                mode="lines", line=dict(color="#64748b", width=2.0),
                showlegend=False, hoverinfo="skip",
            ),
        ]
        u = np.linspace(0.0, 2.0 * np.pi, 20)
        v = np.linspace(0.0, np.pi, 14)
        uu, vv = np.meshgrid(u, v)
        traces.append(
            go.Mesh3d(
                x=(r * np.cos(uu) * np.sin(vv)).ravel(),
                y=(r * np.sin(uu) * np.sin(vv)).ravel(),
                z=(r * np.cos(vv)).ravel(),
                alphahull=0,
                color="#94a3b8",
                opacity=0.07,
                showlegend=False,
                hoverinfo="skip",
            )
        )
        return traces

    # Default: cuboid wireframe
    x0, x1 = bounds[0]
    y0, y1 = bounds[1]
    z0, z1 = bounds[2]
    label = (
        f"试样边界 ({geom['label']})"
        if geom is not None and "label" in geom
        else f"试样边界 ({x1-x0:g}×{y1-y0:g}×{z1-z0:g} mm)"
    )
    edges = [
        ([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [z0, z0, z0, z0, z0]),
        ([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [z1, z1, z1, z1, z1]),
        ([x0, x0], [y0, y0], [z0, z1]),
        ([x1, x1], [y0, y0], [z0, z1]),
        ([x1, x1], [y1, y1], [z0, z1]),
        ([x0, x0], [y1, y1], [z0, z1]),
    ]
    traces = []
    for idx, (ex, ey, ez) in enumerate(edges):
        traces.append(
            go.Scatter3d(
                x=ex,
                y=ey,
                z=ez,
                mode="lines",
                line=dict(color="#444444", width=3),
                name=label if idx == 0 else None,
                showlegend=(idx == 0),
                hoverinfo="skip",
            )
        )
    return traces


def _ellipsoid_mesh_trace(
    ellipsoid: Dict[str, Any], name: str = "68% 置信椭球", color: str = "#e74c3c", opacity: float = 0.25
) -> go.Mesh3d:
    u = np.linspace(0, 2 * np.pi, 22)
    v = np.linspace(0, np.pi, 14)
    uu, vv = np.meshgrid(u, v)
    sphere = np.stack(
        [
            np.cos(uu) * np.sin(vv),
            np.sin(uu) * np.sin(vv),
            np.cos(vv),
        ],
        axis=-1,
    )  # (14, 22, 3)

    radii = np.asarray(ellipsoid["radii"], dtype=np.float64)
    axes = np.asarray(ellipsoid["axes"], dtype=np.float64)
    center = np.asarray(ellipsoid["center"], dtype=np.float64)

    pts = (sphere * radii[None, None, :]) @ axes.T + center[None, None, :]
    return go.Mesh3d(
        x=pts[:, :, 0].ravel(),
        y=pts[:, :, 1].ravel(),
        z=pts[:, :, 2].ravel(),
        alphahull=0,
        color=color,
        opacity=opacity,
        name=name,
        showlegend=True,
        hoverinfo="skip",
    )


def plot_specimen_3d(
    sensors: np.ndarray,
    bounds: np.ndarray,
    sensor_ids: Optional[Sequence[str]] = None,
    events_xyz: Optional[np.ndarray] = None,
    color_vals: Optional[np.ndarray] = None,
    color_title: str = "数值",
    crack_types: Optional[Sequence[str]] = None,
    electrodes: Optional[np.ndarray] = None,
    electrode_ids: Optional[Sequence[str]] = None,
    highlight_idx: Optional[int] = None,
    ellipsoid: Optional[Dict[str, Any]] = None,
    ellipsoid_outer: Optional[Dict[str, Any]] = None,
    scatter_pts: Optional[np.ndarray] = None,
    scatter_w: Optional[np.ndarray] = None,
    reloc_from: Optional[np.ndarray] = None,
    title: str = "煤岩试件 3D 微破裂空间分布",
    geom: Optional[Dict[str, Any]] = None,
    sensor_normals: Optional[np.ndarray] = None,
    show_normals: bool = False,
    highlight_sensor_idx: Optional[int] = None,
) -> go.Figure:
    """Interactive 3D Plotly figure of the specimen (cuboid/cylinder/sphere), sensors, and localized AE events."""
    fig = go.Figure()

    for tr in _specimen_wireframe_traces(bounds, geom=geom):
        fig.add_trace(tr)

    if sensor_ids is None:
        sensor_ids = [f"AE{i+1}" for i in range(len(sensors))]

    s_colors = ["#147d78"] * len(sensors)
    s_sizes = [7] * len(sensors)
    if highlight_sensor_idx is not None and 0 <= highlight_sensor_idx < len(sensors):
        s_colors[highlight_sensor_idx] = "#dc2626"
        s_sizes[highlight_sensor_idx] = 10

    fig.add_trace(
        go.Scatter3d(
            x=sensors[:, 0],
            y=sensors[:, 1],
            z=sensors[:, 2],
            mode="markers+text",
            text=list(sensor_ids),
            textposition="top center",
            marker=dict(size=s_sizes, color=s_colors, symbol="diamond", line=dict(color="#111", width=1)),
            name=f"AE 传感器 ({len(sensors)}通道)",
            hovertemplate="%{text}<br>X=%{x:.1f} mm<br>Y=%{y:.1f} mm<br>Z=%{z:.1f} mm<extra></extra>",
        )
    )

    if show_normals and sensor_normals is not None and len(sensor_normals) == len(sensors):
        span = float(np.min(bounds[:, 1] - bounds[:, 0]))
        arrow_len = max(5.0, 0.16 * span)
        nx_l, ny_l, nz_l = [], [], []
        for p, n in zip(sensors, sensor_normals):
            tip = p + n * arrow_len
            nx_l.extend([p[0], tip[0], None])
            ny_l.extend([p[1], tip[1], None])
            nz_l.extend([p[2], tip[2], None])
        fig.add_trace(
            go.Scatter3d(
                x=nx_l, y=ny_l, z=nz_l,
                mode="lines",
                line=dict(color="#dc2626", width=3.2),
                name="传感器外法向 (SiGMA)",
                hoverinfo="skip",
            )
        )

    if electrodes is not None and len(electrodes) > 0:
        e_ids = list(electrode_ids) if electrode_ids is not None else [f"电极片{i+1}" for i in range(len(electrodes))]
        fig.add_trace(
            go.Scatter3d(
                x=electrodes[:, 0],
                y=electrodes[:, 1],
                z=electrodes[:, 2],
                mode="markers+text",
                text=e_ids,
                textposition="bottom center",
                marker=dict(size=6, color="#d95f02", symbol="square", opacity=0.85),
                name="铜片电极 (仅展示)",
            )
        )

    # Optional Oct-Tree probability cloud
    if scatter_pts is not None and len(scatter_pts) > 0:
        w = np.ones(len(scatter_pts)) if scatter_w is None else np.asarray(scatter_w, dtype=float)
        w_norm = w / (np.max(w) + 1e-30)
        fig.add_trace(
            go.Scatter3d(
                x=scatter_pts[:, 0],
                y=scatter_pts[:, 1],
                z=scatter_pts[:, 2],
                mode="markers",
                marker=dict(
                    size=3 + 5 * np.sqrt(w_norm),
                    color=w_norm,
                    colorscale="YlOrRd",
                    opacity=0.45,
                    colorbar=dict(
                        title=dict(text="相对概率", font=dict(size=11, family=FONT_STACK)),
                        tickfont=dict(size=10, family=FONT_STACK),
                        x=1.02,
                        thickness=14,
                        len=0.58,
                        y=0.52,
                    ),
                ),
                name="Oct-Tree 后验概率云",
                hovertemplate="X=%{x:.1f}, Y=%{y:.1f}, Z=%{z:.1f} mm<br>相对概率=%{marker.color:.3f}<extra></extra>",
            )
        )

    # Optional initial locations & displacement vectors (HypoDD)
    if reloc_from is not None and events_xyz is not None:
        valid_r = np.all(np.isfinite(reloc_from), axis=1) & np.all(np.isfinite(events_xyz), axis=1)
        if np.any(valid_r):
            fig.add_trace(
                go.Scatter3d(
                    x=reloc_from[valid_r, 0],
                    y=reloc_from[valid_r, 1],
                    z=reloc_from[valid_r, 2],
                    mode="markers",
                    marker=dict(size=4, color="#999999", opacity=0.5),
                    name="重定位前 (初始定位)",
                )
            )
            lx, ly, lz = [], [], []
            for p0, p1 in zip(reloc_from[valid_r], events_xyz[valid_r]):
                lx.extend([p0[0], p1[0], None])
                ly.extend([p0[1], p1[1], None])
                lz.extend([p0[2], p1[2], None])
            fig.add_trace(
                go.Scatter3d(
                    x=lx,
                    y=ly,
                    z=lz,
                    mode="lines",
                    line=dict(color="rgba(100,100,100,0.4)", width=2),
                    name="重定位位移矢量",
                    hoverinfo="skip",
                )
            )

    # Localized AE events
    if events_xyz is not None and len(events_xyz) > 0:
        valid = np.all(np.isfinite(events_xyz), axis=1)
        if crack_types is not None:
            for ctype, col in CRACK_COLORS.items():
                idxs = [i for i in range(len(events_xyz)) if valid[i] and crack_types[i] == ctype]
                if not idxs:
                    continue
                pts = events_xyz[idxs]
                fig.add_trace(
                    go.Scatter3d(
                        x=pts[:, 0],
                        y=pts[:, 1],
                        z=pts[:, 2],
                        mode="markers",
                        marker=dict(size=6, color=col, opacity=0.9, line=dict(color="#fff", width=0.5)),
                        name=f"{ctype} ({len(idxs)})",
                        customdata=idxs,
                        hovertemplate="事件 #%{customdata}<br>X=%{x:.1f}, Y=%{y:.1f}, Z=%{z:.1f} mm<extra></extra>",
                    )
                )
        elif np.any(valid):
            pts = events_xyz[valid]
            v_idx = np.where(valid)[0]
            if color_vals is not None:
                cvals = np.asarray(color_vals, dtype=float)[valid]
                marker = dict(
                    size=5.5,
                    color=cvals,
                    colorscale="Viridis",
                    opacity=0.9,
                    colorbar=dict(
                        title=dict(text=color_title, font=dict(size=11, family=FONT_STACK)),
                        tickfont=dict(size=10, family=FONT_STACK),
                        x=1.02,
                        thickness=14,
                        len=0.58,
                        y=0.52,
                    ),
                )
            else:
                marker = dict(size=5.5, color="#2563eb", opacity=0.88)
            fig.add_trace(
                go.Scatter3d(
                    x=pts[:, 0],
                    y=pts[:, 1],
                    z=pts[:, 2],
                    mode="markers",
                    marker=marker,
                    name=f"定位微破裂事件 ({len(pts)})",
                    customdata=v_idx,
                    hovertemplate="事件 #%{customdata}<br>X=%{x:.1f}, Y=%{y:.1f}, Z=%{z:.1f} mm<extra></extra>",
                )
            )

        if highlight_idx is not None and 0 <= highlight_idx < len(events_xyz) and valid[highlight_idx]:
            hp = events_xyz[highlight_idx]
            fig.add_trace(
                go.Scatter3d(
                    x=[hp[0]],
                    y=[hp[1]],
                    z=[hp[2]],
                    mode="markers",
                    marker=dict(size=10, color="#ef4444", symbol="cross", line=dict(color="#111", width=2)),
                    name=f"当前选中事件 #{highlight_idx}",
                )
            )

    if ellipsoid is not None:
        fig.add_trace(_ellipsoid_mesh_trace(ellipsoid, name="68% 置信椭球", color="#e74c3c", opacity=0.28))
    if ellipsoid_outer is not None:
        fig.add_trace(_ellipsoid_mesh_trace(ellipsoid_outer, name="95% 置信椭球", color="#f39c12", opacity=0.14))

    top_m = 36 if title else 10
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, family=FONT_STACK, color="#0f172a"), x=0.01) if title else None,
        template="plotly_white",
        font=dict(family=FONT_STACK, color="#1e293b"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=460,
        margin=dict(l=0, r=0, t=top_m, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.05,
            xanchor="center",
            x=0.5,
            font=dict(size=11, family=FONT_STACK),
        ),
        scene=dict(
            xaxis_title="X (mm)",
            yaxis_title="Y (mm)",
            zaxis_title="Z (mm)",
            xaxis=dict(
                range=[bounds[0, 0] - 4, bounds[0, 1] + 4],
                title_font=dict(size=11, family=FONT_STACK),
                tickfont=dict(size=10, family=FONT_STACK),
            ),
            yaxis=dict(
                range=[bounds[1, 0] - 4, bounds[1, 1] + 4],
                title_font=dict(size=11, family=FONT_STACK),
                tickfont=dict(size=10, family=FONT_STACK),
            ),
            zaxis=dict(
                range=[bounds[2, 0] - 4, bounds[2, 1] + 4],
                title_font=dict(size=11, family=FONT_STACK),
                tickfont=dict(size=10, family=FONT_STACK),
            ),
            aspectmode="data",
            camera=dict(eye=dict(x=1.65, y=1.35, z=0.95)),
        ),
    )
    return fig


def plot_6ch_waveforms(
    waveforms_6: np.ndarray,
    k_picks: np.ndarray,
    first_peak_idxs: np.ndarray,
    polarities: np.ndarray,
    snrs: np.ndarray,
    channel_mask: np.ndarray,
    fs: float = 1_000_000.0,
    pretrigger: int = 256,
    sensor_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """Plot 6-channel AE waveforms stacked vertically with P-wave onset and polarity markers."""
    if sensor_ids is None:
        sensor_ids = [f"AE{i+1}" for i in range(6)]
    n_samples = waveforms_6.shape[1]
    t_us = (np.arange(n_samples) - pretrigger) * (1e6 / fs)

    fig = make_subplots(
        rows=6,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        subplot_titles=[
            f"{sensor_ids[c]} | 初至 {(k_picks[c]-pretrigger)*1e6/fs:+.1f} µs | 极性 {'+' if polarities[c]>0 else ('-' if polarities[c]<0 else '0')} | SNR {snrs[c]:.1f}"
            if channel_mask[c]
            else f"{sensor_ids[c]} (无触发)"
            for c in range(6)
        ],
    )

    for c in range(6):
        row = c + 1
        if not channel_mask[c]:
            fig.add_trace(
                go.Scatter(x=t_us, y=np.zeros(n_samples), line=dict(color="#ccc"), showlegend=False),
                row=row,
                col=1,
            )
            continue

        w = waveforms_6[c].astype(np.float64)
        w = w - np.mean(w[:100])
        fig.add_trace(
            go.Scatter(
                x=t_us,
                y=w,
                mode="lines",
                line=dict(color="#2b5f75", width=1.15),
                name=sensor_ids[c],
                showlegend=False,
            ),
            row=row,
            col=1,
        )
        t_pick = (int(k_picks[c]) - pretrigger) * (1e6 / fs)
        fig.add_vline(x=t_pick, line_color="#ef4444", line_width=1.8, line_dash="dash", row=row, col=1)

        fp_idx = int(first_peak_idxs[c])
        if 0 <= fp_idx < n_samples:
            t_fp = (fp_idx - pretrigger) * (1e6 / fs)
            pol_col = "#16a34a" if polarities[c] > 0 else "#dc2626"
            fig.add_trace(
                go.Scatter(
                    x=[t_fp],
                    y=[w[fp_idx]],
                    mode="markers",
                    marker=dict(size=8, color=pol_col, symbol="circle"),
                    showlegend=False,
                    hovertemplate="初动峰值<br>t=%{x:.1f} µs<br>amp=%{y:.1f}<extra></extra>",
                ),
                row=row,
                col=1,
            )

    fig.update_xaxes(title_text="相对触发时间 (µs)", row=6, col=1, range=[-120, 320])
    fig.update_xaxes(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1", tickfont=dict(family=FONT_STACK, size=10))
    fig.update_yaxes(gridcolor="#eef2f6", zerolinecolor="#cbd5e1", tickfont=dict(family=FONT_STACK, size=10))
    fig.update_annotations(font=dict(size=10.5, family=FONT_STACK, color="#334155"))
    fig.update_layout(
        template="plotly_white",
        font=dict(family=FONT_STACK, color="#1e293b"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=650,
        margin=dict(l=46, r=16, t=30, b=42),
    )
    return fig


def plot_bayesian_slices(res: Dict[str, Any], sensors: np.ndarray) -> go.Figure:
    """Plot XY, XZ, YZ marginal posterior contours and P(Vp | D) velocity posterior."""
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "X-Y 后验 P(x, y | D)",
            "X-Z 后验 P(x, z | D)",
            "Y-Z 后验 P(y, z | D)",
            "波速后验 P(Vp | D)",
        ],
        horizontal_spacing=0.22,
        vertical_spacing=0.22,
    )

    xm, ym, zm = res["x_map"]
    gx, gy, gz = res["gx"], res["gy"], res["gz"]

    # XY slice (slice_xy shape is (nx, ny) -> transpose to (ny, nx) for y on vertical)
    fig.add_trace(
        go.Contour(
            x=gx, y=gy, z=res["slice_xy"].T, colorscale="Hot_r", showscale=False, contours=dict(coloring="heatmap")
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=[xm], y=[ym], mode="markers", marker=dict(color="#2563eb", size=10, symbol="x"), name="MAP 解"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=sensors[:, 0], y=sensors[:, 1], mode="markers", marker=dict(color="#10b981", size=7, symbol="diamond"), name="传感器"),
        row=1, col=1,
    )

    # XZ slice
    fig.add_trace(
        go.Contour(
            x=gx, y=gz, z=res["slice_xz"].T, colorscale="Hot_r", showscale=False, contours=dict(coloring="heatmap")
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=[xm], y=[zm], mode="markers", marker=dict(color="#2563eb", size=10, symbol="x"), showlegend=False),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=sensors[:, 0], y=sensors[:, 2], mode="markers", marker=dict(color="#10b981", size=7, symbol="diamond"), showlegend=False),
        row=1, col=2,
    )

    # YZ slice
    fig.add_trace(
        go.Contour(
            x=gy, y=gz, z=res["slice_yz"].T, colorscale="Hot_r", showscale=False, contours=dict(coloring="heatmap")
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=[ym], y=[zm], mode="markers", marker=dict(color="#2563eb", size=10, symbol="x"), showlegend=False),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=sensors[:, 1], y=sensors[:, 2], mode="markers", marker=dict(color="#10b981", size=7, symbol="diamond"), showlegend=False),
        row=2, col=1,
    )

    # Vp posterior curve
    fig.add_trace(
        go.Scatter(
            x=res["vp_grid"],
            y=res["vp_pdf"],
            mode="lines+markers",
            fill="tozeroy",
            line=dict(color="#1d4ed8", width=2.2),
            name="P(Vp | D)",
        ),
        row=2, col=2,
    )
    fig.add_vline(x=res["vp_map"], line_color="#dc2626", line_dash="dash", row=2, col=2)

    fig.update_xaxes(title_text="X (mm)", title_standoff=4, row=1, col=1)
    fig.update_yaxes(title_text="Y (mm)", title_standoff=4, row=1, col=1)
    fig.update_xaxes(title_text="X (mm)", title_standoff=4, row=1, col=2)
    fig.update_yaxes(title_text="Z (mm)", title_standoff=4, row=1, col=2)
    fig.update_xaxes(title_text="Y (mm)", title_standoff=4, row=2, col=1)
    fig.update_yaxes(title_text="Z (mm)", title_standoff=4, row=2, col=1)
    fig.update_xaxes(title_text="P 波波速 Vp (km/s)", title_standoff=4, row=2, col=2)
    fig.update_yaxes(title_text="概率密度", title_standoff=4, row=2, col=2)

    fig.update_annotations(font=dict(size=12, family=FONT_STACK, color="#0f172a"))
    fig.update_layout(
        template="plotly_white",
        font=dict(family=FONT_STACK, size=11, color="#1e293b"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=570,
        margin=dict(l=52, r=18, t=64, b=46),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="center",
            x=0.5,
            font=dict(size=11, family=FONT_STACK),
        ),
    )
    return fig


def _project_lower_hemisphere(az_deg: np.ndarray, ih_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Equal-area (Lambert) lower-hemisphere projection (auto-flips upper-hemisphere rays)."""
    az = np.asarray(az_deg, dtype=np.float64).copy()
    ih = np.asarray(ih_deg, dtype=np.float64).copy()
    upper = ih > 90.0
    ih[upper] = 180.0 - ih[upper]
    az[upper] = (az[upper] + 180.0) % 360.0
    r = np.sqrt(2.0) * np.sin(np.radians(ih) * 0.5)
    x = r * np.sin(np.radians(az))
    y = r * np.cos(np.radians(az))
    return x, y


def plot_beachball_dc(
    strike: float,
    dip: float,
    rake: float,
    az_deg: Optional[np.ndarray] = None,
    ih_deg: Optional[np.ndarray] = None,
    pol_obs: Optional[np.ndarray] = None,
    alt_planes: Optional[List[Tuple[float, float, float]]] = None,
    title: str = "震源机制沙滩球 (FOCMEC/HASH)",
) -> plt.Figure:
    """Plot lower-hemisphere DC beachball with HASH uncertainty planes and station polarities."""
    fig, ax = plt.subplots(figsize=(4.4, 4.7), dpi=140)
    grid = np.linspace(-1.0, 1.0, 220)
    X, Y = np.meshgrid(grid, grid)
    R2 = X * X + Y * Y
    inside = R2 <= 1.0

    R = np.sqrt(np.clip(R2, 0.0, 1.0))
    ih = np.degrees(2.0 * np.arcsin(np.clip(R / np.sqrt(2.0), 0.0, 1.0)))
    az = np.degrees(np.arctan2(X, Y)) % 360.0

    rp = p_radiation_pattern(
        np.array([[strike]]), np.array([[dip]]), np.array([[rake]]), az.ravel()[None, :], ih.ravel()[None, :]
    ).reshape(X.shape)
    rp_masked = np.where(inside, rp, np.nan)

    ax.contourf(X, Y, rp_masked, levels=[-10.0, 0.0, 10.0], colors=["#f8fafc", "#2563eb"], alpha=0.82)

    # Overlay HASH alternative acceptable nodal planes in light gray
    if alt_planes:
        for s_a, d_a, r_a in alt_planes[:20]:
            rp_a = p_radiation_pattern(
                np.array([[s_a]]), np.array([[d_a]]), np.array([[r_a]]), az.ravel()[None, :], ih.ravel()[None, :]
            ).reshape(X.shape)
            ax.contour(X, Y, np.where(inside, rp_a, np.nan), levels=[0.0], colors="#94a3b8", linewidths=0.7, alpha=0.55)

    # Preferred nodal planes in bold
    ax.contour(X, Y, rp_masked, levels=[0.0], colors="#0f172a", linewidths=1.8)

    # Outer circle
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#0f172a", lw=1.6)

    if az_deg is not None and ih_deg is not None and pol_obs is not None:
        sx, sy = _project_lower_hemisphere(az_deg, ih_deg)
        pos = pol_obs > 0
        neg = pol_obs < 0
        if np.any(pos):
            ax.scatter(sx[pos], sy[pos], s=58, c="#dc2626", edgecolors="#111", zorder=6, label="压缩 (+)")
        if np.any(neg):
            ax.scatter(sx[neg], sy[neg], s=58, facecolors="#ffffff", edgecolors="#111", linewidths=1.4, zorder=6, label="膨胀 (-)")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=2,
            fontsize=8.5,
            frameon=False,
        )

    ax.set_aspect("equal")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.axis("off")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def plot_beachball_mt(
    M: np.ndarray,
    az_deg: Optional[np.ndarray] = None,
    ih_deg: Optional[np.ndarray] = None,
    pol_obs: Optional[np.ndarray] = None,
    title: str = "全矩张量沙滩球 (SiGMA)",
) -> plt.Figure:
    """Plot lower-hemisphere full moment tensor radiation pattern gamma^T M gamma."""
    fig, ax = plt.subplots(figsize=(4.4, 4.7), dpi=140)
    grid = np.linspace(-1.0, 1.0, 220)
    X, Y = np.meshgrid(grid, grid)
    R2 = X * X + Y * Y
    inside = R2 <= 1.0

    R = np.sqrt(np.clip(R2, 0.0, 1.0))
    ih = 2.0 * np.arcsin(np.clip(R / np.sqrt(2.0), 0.0, 1.0))
    az = np.arctan2(X, Y)

    # Local Cartesian (x=E, y=N, z=Up -> lower hemisphere has z=-cos(ih))
    gx = np.sin(ih) * np.sin(az)
    gy = np.sin(ih) * np.cos(az)
    gz = -np.cos(ih)

    rp = (
        M[0, 0] * gx * gx
        + M[1, 1] * gy * gy
        + M[2, 2] * gz * gz
        + 2.0 * M[0, 1] * gx * gy
        + 2.0 * M[0, 2] * gx * gz
        + 2.0 * M[1, 2] * gy * gz
    )
    rp_masked = np.where(inside, rp, np.nan)

    # Handle pure isotropic (+ or -) where rp never crosses zero
    vmax = float(np.nanmax(np.abs(rp_masked))) + 1e-12
    ax.contourf(X, Y, rp_masked, levels=[-10 * vmax, 0.0, 10 * vmax], colors=["#f8fafc", "#dc2626"], alpha=0.80)
    if np.nanmin(rp_masked) < 0 < np.nanmax(rp_masked):
        ax.contour(X, Y, rp_masked, levels=[0.0], colors="#0f172a", linewidths=1.6)

    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#0f172a", lw=1.6)

    if az_deg is not None and ih_deg is not None and pol_obs is not None:
        sx, sy = _project_lower_hemisphere(az_deg, ih_deg)
        pos = pol_obs > 0
        neg = pol_obs < 0
        if np.any(pos):
            ax.scatter(sx[pos], sy[pos], s=58, c="#111111", edgecolors="#fff", zorder=6, label="压缩 (+)")
        if np.any(neg):
            ax.scatter(sx[neg], sy[neg], s=58, facecolors="#ffffff", edgecolors="#111", linewidths=1.4, zorder=6, label="膨胀 (-)")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=2,
            fontsize=8.5,
            frameon=False,
        )

    ax.set_aspect("equal")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.axis("off")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def plot_hudson_diagram(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    crack_types: Optional[Sequence[str]] = None,
    highlight_idx: Optional[int] = None,
    title: str = "Hudson 震源类型图 (全矩张量分解)",
) -> plt.Figure:
    """Plot Hudson (1989) T-k source-type diamond diagram."""
    fig, ax = plt.subplots(figsize=(5.5, 4.9), dpi=140)

    # Diamond boundary |u| + |v| = 1
    bx = [0.0, 1.0, 0.0, -1.0, 0.0]
    by = [1.0, 0.0, -1.0, 0.0, 1.0]
    ax.plot(bx, by, color="#1e293b", lw=1.8)
    ax.plot([-1.0, 1.0], [0.0, 0.0], color="#94a3b8", lw=0.9, ls="--")
    ax.plot([0.0, 0.0], [-1.0, 1.0], color="#94a3b8", lw=0.9, ls="--")

    # Canonical source type annotations
    refs = [
        (0.0, 1.03, "+ISO (膨胀)", "center", "bottom"),
        (0.0, -1.04, "-ISO (塌陷)", "center", "top"),
        (-1.03, 0.0, "+CLVD", "right", "center"),
        (1.03, 0.0, "-CLVD", "left", "center"),
        (0.03, -0.05, "DC", "left", "top"),
    ]
    for rx, ry, lbl, ha, va in refs:
        ax.text(rx, ry, lbl, fontsize=8.5, ha=ha, va=va, color="#334155", fontweight="bold")

    # Tensile crack reference point (Poisson v=0.25 -> T=-1, k=5/9 -> u=-4/9, v=5/9)
    ax.scatter([-4.0 / 9.0, 4.0 / 9.0], [5.0 / 9.0, -5.0 / 9.0], c="#475569", marker="^", s=35, zorder=4)
    ax.text(-4.0 / 9.0 - 0.05, 5.0 / 9.0 + 0.03, "张拉裂纹", fontsize=8, ha="right", color="#475569")
    ax.text(4.0 / 9.0 + 0.05, -5.0 / 9.0 - 0.03, "闭合裂纹", fontsize=8, ha="left", color="#475569")

    valid = np.isfinite(u_arr) & np.isfinite(v_arr)
    if crack_types is not None:
        for ctype, col in CRACK_COLORS.items():
            idxs = [i for i in range(len(u_arr)) if valid[i] and crack_types[i] == ctype]
            if idxs:
                ax.scatter(u_arr[idxs], v_arr[idxs], s=34, c=col, alpha=0.82, edgecolors="#fff", linewidths=0.4, label=f"{ctype} ({len(idxs)})", zorder=5)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.03),
            ncol=3,
            fontsize=8,
            frameon=False,
        )
    elif np.any(valid):
        ax.scatter(u_arr[valid], v_arr[valid], s=32, c="#2563eb", alpha=0.8, zorder=5)

    if highlight_idx is not None and 0 <= highlight_idx < len(u_arr) and valid[highlight_idx]:
        ax.scatter([u_arr[highlight_idx]], [v_arr[highlight_idx]], s=110, c="#facc15", edgecolors="#111", marker="*", zorder=7)

    ax.set_aspect("equal")
    ax.set_xlim(-1.34, 1.34)
    ax.set_ylim(-1.24, 1.22)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    fig.tight_layout()
    return fig


def plot_surface_picker_2d(
    geom: Dict[str, Any],
    face: str,
    sensors: np.ndarray,
    sensor_ids: Sequence[str],
    active_ch_idx: int,
    grid_n: int = 13,
) -> go.Figure:
    """Interactive 2D surface coordinate picker (click any grid point to place the selected AE channel)."""
    meta = get_face_uv_meta(geom, face)
    u0, u1 = meta["u_range"]
    v0, v1 = meta["v_range"]
    is_circle = bool(meta.get("is_circle", False))

    gu = np.linspace(u0, u1, grid_n)
    gv = np.linspace(v0, v1, grid_n)
    UU, VV = np.meshgrid(gu, gv)
    pts_u = UU.ravel()
    pts_v = VV.ravel()

    if is_circle:
        rad = float(meta["radius"])
        keep = (pts_u**2 + pts_v**2) <= (rad * 1.001) ** 2
        pts_u = pts_u[keep]
        pts_v = pts_v[keep]

    fig = go.Figure()

    # Face boundary outline
    if is_circle:
        rad = float(meta["radius"])
        ang = np.linspace(0.0, 2.0 * np.pi, 90)
        fig.add_trace(
            go.Scatter(
                x=rad * np.cos(ang),
                y=rad * np.sin(ang),
                mode="lines",
                line=dict(color="#334155", width=2),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[u0, u1, u1, u0, u0],
                y=[v0, v0, v1, v1, v0],
                mode="lines",
                line=dict(color="#334155", width=2),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Clickable surface grid points
    cdata = np.column_stack([pts_u, pts_v])
    fig.add_trace(
        go.Scatter(
            x=pts_u,
            y=pts_v,
            mode="markers",
            marker=dict(size=8, color="rgba(20, 125, 120, 0.18)", line=dict(color="rgba(20,125,120,0.38)", width=0.8)),
            customdata=cdata,
            name="点击网格选点",
            hovertemplate=f"{meta['u_label']}=%{{x:.1f}}<br>{meta['v_label']}=%{{y:.1f}}<br>(点击标定当前通道)<extra></extra>",
        )
    )

    # Existing sensors on this face
    other_u, other_v, other_lbl = [], [], []
    act_u, act_v, act_lbl = [], [], []
    for idx, (pt, sid) in enumerate(zip(sensors, sensor_ids)):
        uv = xyz_to_face_uv(pt, geom, face, tol=1.5)
        if uv is None:
            continue
        if idx == active_ch_idx:
            act_u.append(uv[0])
            act_v.append(uv[1])
            act_lbl.append(str(sid))
        else:
            other_u.append(uv[0])
            other_v.append(uv[1])
            other_lbl.append(str(sid))

    if other_u:
        fig.add_trace(
            go.Scatter(
                x=other_u,
                y=other_v,
                mode="markers+text",
                text=other_lbl,
                textposition="top center",
                marker=dict(size=11, color="#147d78", symbol="diamond", line=dict(color="#111", width=1)),
                name="本面已标定通道",
                hoverinfo="text",
            )
        )
    if act_u:
        fig.add_trace(
            go.Scatter(
                x=act_u,
                y=act_v,
                mode="markers+text",
                text=act_lbl,
                textposition="top center",
                marker=dict(size=13, color="#dc2626", symbol="diamond", line=dict(color="#111", width=1.4)),
                name=f"当前编辑 ({sensor_ids[active_ch_idx]})",
                hoverinfo="text",
            )
        )

    du = max(1.0, (u1 - u0) * 0.06)
    dv = max(1.0, (v1 - v0) * 0.08)
    fig.update_layout(
        template="plotly_white",
        font=dict(family=FONT_STACK, size=11, color="#1e293b"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=310,
        margin=dict(l=48, r=14, t=26, b=42),
        clickmode="event+select",
        xaxis=dict(title=meta["u_label"], range=[u0 - du, u1 + du], gridcolor="#eef2f6"),
        yaxis=dict(
            title=meta["v_label"],
            range=[v0 - dv, v1 + dv],
            gridcolor="#eef2f6",
            scaleanchor="x" if is_circle else None,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=10, family=FONT_STACK)),
    )
    return fig
