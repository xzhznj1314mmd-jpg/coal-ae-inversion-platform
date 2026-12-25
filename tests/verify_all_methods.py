"""End-to-end automated verification for all 5 inversion methods, DTA parser, and plotting."""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.bayesian_loc import bayesian_localize_3d, bayesian_localize_batch, run_averbuch_2025_2d_demo
from core.dta_parser import (
    DEFAULT_BOUNDS,
    DEFAULT_SENSOR_NORMALS,
    DEFAULT_SENSORS,
    group_coincident_events,
    load_sample_npz,
    parse_dta_waveforms,
)
from core.focal_polarity import generate_synthetic_16sta_benchmark, invert_focal_mechanism_hash
from core.hypodd_reloc import hypodd_relocate
from core.nonlinloc_octree import nonlinloc_octree_batch, nonlinloc_octree_single
from core.plotting import (
    plot_6ch_waveforms,
    plot_bayesian_slices,
    plot_beachball_dc,
    plot_beachball_mt,
    plot_hudson_diagram,
    plot_specimen_3d,
    plot_surface_picker_2d,
)
from core.sigma_mt import forward_sigma_amplitudes, invert_sigma_batch, invert_sigma_single
from core.signal_processing import process_dataset_picks
from core.specimen_geometry import (
    check_array_geometry,
    check_channel_residuals,
    check_surface_snapping,
    default_sensors_for_geom,
    geom_bounds_array,
    get_faces_for_geom,
    is_inside_specimen,
    make_cuboid_geom,
    make_cylinder_geom,
    make_sphere_geom,
    surface_distance,
    surface_uv_to_xyz_normal,
    verify_known_source,
)


def test_synthetic_ground_truth() -> None:
    print("1. Synthetic ground-truth recovery tests...")
    true_pt = np.array([22.0, 48.0, 25.0], dtype=np.float64)
    true_vp = 1.8
    dists = np.linalg.norm(DEFAULT_SENSORS - true_pt[None, :], axis=1)
    arr = dists / true_vp
    arr -= arr.min()
    mask = np.ones(6, dtype=bool)

    # Bayesian 3D
    res_b = bayesian_localize_3d(arr, mask, DEFAULT_SENSORS, DEFAULT_BOUNDS, vp_range=(1.0, 3.0), n_vp=21, dx=2.0)
    err_b = float(np.linalg.norm(res_b["x_map"] - true_pt))
    assert res_b["valid"] and err_b < 2.5, f"Bayesian 3D error too large: {err_b:.2f} mm"
    print(f"  [PASS] Bayesian 3D: err={err_b:.2f} mm, vp_map={res_b['vp_map']:.2f} km/s")

    # Averbuch 2025 2D demo
    demo = run_averbuch_2025_2d_demo()
    assert demo["err_both_m"] < demo["err_tdoa_m"], "TDOA+Azimuth should beat TDOA-only"
    print(f"  [PASS] Averbuch 2025 2D: TDOA={demo['err_tdoa_m']:.1f}m -> TDOA+Az={demo['err_both_m']:.1f}m")

    # NonLinLoc Oct-Tree (EDT & L2)
    for lk in ("edt", "l2"):
        res_n = nonlinloc_octree_single(arr, mask, DEFAULT_SENSORS, DEFAULT_BOUNDS, vp=true_vp, likelihood=lk, n_subdiv=500)
        err_n = float(np.linalg.norm(res_n["x_ml"] - true_pt))
        assert res_n["valid"] and err_n < 2.5, f"NonLinLoc ({lk}) error too large: {err_n:.2f} mm"
        print(f"  [PASS] NonLinLoc Oct-Tree ({lk.upper()}): err={err_n:.2f} mm")

    # HypoDD synthetic perturbed cluster
    rng = np.random.default_rng(123)
    n_syn = 16
    true_cluster = np.column_stack(
        [
            25.0 + rng.uniform(-6, 6, n_syn),
            50.0 + rng.uniform(-10, 10, n_syn),
            25.0 + rng.uniform(-6, 6, n_syn),
        ]
    )
    arr_syn = np.zeros((n_syn, 6))
    for i in range(n_syn):
        d_i = np.linalg.norm(DEFAULT_SENSORS - true_cluster[i : i + 1], axis=1) / true_vp
        arr_syn[i] = d_i - d_i.min()
    init_perturbed = true_cluster + rng.normal(0.0, 2.5, size=true_cluster.shape)
    dd_syn = hypodd_relocate(
        init_perturbed,
        arr_syn,
        np.ones((n_syn, 6), dtype=bool),
        DEFAULT_SENSORS,
        DEFAULT_BOUNDS,
        vp=true_vp,
        max_sep=35.0,
        use_wcc=False,
        n_iter=8,
        damp=0.5,
    )
    drop_ratio = 1.0 - dd_syn["dd_rms_final"] / dd_syn["dd_rms_init"]
    assert dd_syn["valid"] and drop_ratio > 0.60, f"HypoDD RMS drop too small: {drop_ratio:.2%}"
    print(f"  [PASS] HypoDD synthetic: DD RMS {dd_syn['dd_rms_init']:.3f} -> {dd_syn['dd_rms_final']:.3f} us (-{drop_ratio*100:.1f}%)")

    # FOCMEC/HASH 16-station synthetic benchmark
    bench = generate_synthetic_16sta_benchmark()
    assert bench["valid"] and bench["pref_misfit"] == 0, f"HASH 16-sta benchmark misfit={bench.get('pref_misfit')}"
    print(f"  [PASS] FOCMEC/HASH 16-sta: SDR=({bench['strike']:.1f}, {bench['dip']:.1f}, {bench['rake']:.1f}), grade={bench['grade']}, misfit=0")

    # SiGMA synthetic DC and Tensile moment tensors
    M_dc = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    b_dc = forward_sigma_amplitudes(true_pt, DEFAULT_SENSORS, DEFAULT_SENSOR_NORMALS, M_dc)
    r_dc = invert_sigma_single(true_pt, DEFAULT_SENSORS, DEFAULT_SENSOR_NORMALS, b_dc, mask, reg=1e-6)
    assert r_dc["valid"] and r_dc["ohtsu_X"] > 90.0 and r_dc["r2"] > 0.99, f"SiGMA DC failed: {r_dc}"

    M_ten = np.diag([3.0, 1.0, 1.0])
    b_ten = forward_sigma_amplitudes(true_pt, DEFAULT_SENSORS, DEFAULT_SENSOR_NORMALS, M_ten)
    r_ten = invert_sigma_single(true_pt, DEFAULT_SENSORS, DEFAULT_SENSOR_NORMALS, b_ten, mask, reg=1e-6)
    assert r_ten["valid"] and r_ten["ohtsu_X"] < 10.0 and r_ten["r2"] > 0.99, f"SiGMA Tensile failed: {r_ten}"
    print(f"  [PASS] SiGMA synthetic: DC X={r_dc['ohtsu_X']:.1f}% (R2={r_dc['r2']:.4f}), Tensile X={r_ten['ohtsu_X']:.1f}% (R2={r_ten['r2']:.4f})")


def test_real_data_and_plotting() -> None:
    print("\n2. Real coal AE dataset & plotting end-to-end tests...")
    sample_path = os.path.join(ROOT_DIR, "data", "sample_coal_ae.npz")
    assert os.path.isfile(sample_path), f"Missing sample file: {sample_path}"
    size_mb = os.path.getsize(sample_path) / (1024 * 1024)
    assert size_mb < 2.0, f"Sample file too large: {size_mb:.2f} MB"

    ds = load_sample_npz(sample_path)
    n_ev = ds["waveforms"].shape[0]
    assert n_ev >= 60, f"Expected >=60 events, got {n_ev}"
    print(f"  [PASS] Loaded sample_coal_ae.npz: {n_ev} events, {size_mb:.2f} MB")

    # Optional live streaming DTA parse if AE_SAMPLE_DTA env var is provided
    small_dta = os.environ.get("AE_SAMPLE_DTA", "")
    if small_dta and os.path.isfile(small_dta):
        parsed = parse_dta_waveforms(small_dta, max_waveforms=1000)
        ds_live = group_coincident_events(parsed["records"], fs=parsed["fs"], min_channels=4)
        assert ds_live["waveforms"].shape[0] > 0, "Live DTA streaming produced 0 events"
        print(f"  [PASS] Live DTA streaming parse: {len(parsed['records'])} wfs -> {ds_live['waveforms'].shape[0]} >=4ch events")

    picks = process_dataset_picks(ds, method="aic", use_filter=False)
    picks_sl = process_dataset_picks(ds, method="stalta", use_filter=True)
    assert np.all(np.isfinite(picks["arrival_times_us"])), "NaN in AIC arrivals"
    assert np.all(np.isfinite(picks_sl["arrival_times_us"])), "NaN in STA/LTA arrivals"
    print("  [PASS] AIC & STA/LTA picking + first-motion extraction")

    b_res = bayesian_localize_batch(picks["arrival_times_us"], ds["channel_mask"], DEFAULT_SENSORS, DEFAULT_BOUNDS)
    assert int(np.sum(b_res["valid"])) == n_ev
    print(f"  [PASS] Bayesian 3D batch: {n_ev}/{n_ev}, median RMS={np.nanmedian(b_res['rms_us']):.2f} us")

    n_res = nonlinloc_octree_batch(picks["arrival_times_us"], ds["channel_mask"], DEFAULT_SENSORS, DEFAULT_BOUNDS, vp=1.5, n_subdiv=300)
    assert int(np.sum(n_res["valid"])) == n_ev
    print(f"  [PASS] NonLinLoc Oct-Tree batch: {n_ev}/{n_ev}, median RMS={np.nanmedian(n_res['rms_us']):.2f} us")

    dd_res = hypodd_relocate(
        b_res["locs_map"],
        picks["arrival_times_us"],
        ds["channel_mask"],
        DEFAULT_SENSORS,
        DEFAULT_BOUNDS,
        vp=1.5,
        waveforms=ds["waveforms"],
        k_picks=picks["k_picks"],
        fs=ds["fs"],
        use_wcc=True,
    )
    assert dd_res["valid"] and dd_res["dd_rms_final"] < dd_res["dd_rms_init"]
    print(
        f"  [PASS] HypoDD+WCC real data: pairs={dd_res['n_pairs']}, cc_obs={dd_res['n_cc_obs']}, "
        f"DD RMS {dd_res['dd_rms_init']:.2f} -> {dd_res['dd_rms_final']:.2f} us"
    )

    f_res = invert_focal_mechanism_hash(
        b_res["locs_map"][0], DEFAULT_SENSORS, picks["polarities"][0], ds["channel_mask"][0]
    )
    assert f_res["valid"]
    print(f"  [PASS] FOCMEC/HASH real event #0: SDR=({f_res['strike']:.1f}, {f_res['dip']:.1f}, {f_res['rake']:.1f}), grade={f_res['grade']}")

    mt_res = invert_sigma_batch(
        b_res["locs_map"], DEFAULT_SENSORS, DEFAULT_SENSOR_NORMALS, picks["first_amps"], ds["channel_mask"]
    )
    assert int(np.sum(mt_res["valid"])) == n_ev
    print(f"  [PASS] SiGMA MT batch: {n_ev}/{n_ev} valid, median R2={np.nanmedian(mt_res['r2']):.3f}")

    # Smoke-test all plotting functions
    _ = plot_specimen_3d(DEFAULT_SENSORS, DEFAULT_BOUNDS, events_xyz=b_res["locs_map"], ellipsoid=n_res["details"][0]["ellipsoid_68"])
    _ = plot_6ch_waveforms(
        ds["waveforms"][0], picks["k_picks"][0], picks["first_peak_idxs"][0], picks["polarities"][0], picks["snrs"][0], ds["channel_mask"][0]
    )
    _ = plot_bayesian_slices(b_res["details"][0], DEFAULT_SENSORS)
    fig1 = plot_beachball_dc(f_res["strike"], f_res["dip"], f_res["rake"], f_res["az_deg"], f_res["ih_deg"], f_res["pol_obs"], f_res["alt_planes"])
    plt.close(fig1)
    fig2 = plot_beachball_mt(mt_res["details"][0]["M_norm"])
    plt.close(fig2)
    fig3 = plot_hudson_diagram(mt_res["hudson_u"], mt_res["hudson_v"], mt_res["crack_types"])
    plt.close(fig3)
    print("  [PASS] All Plotly & Matplotlib plotting functions generated cleanly")


def test_specimen_geometry_and_diagnostics() -> None:
    print("\n3. Specimen geometry (cuboid/cylinder/sphere) & 4-item diagnostics tests...")
    geoms = [
        (make_cuboid_geom(50.0, 100.0, 50.0), np.array([22.0, 48.0, 25.0])),
        (make_cylinder_geom(50.0, 100.0), np.array([5.0, -4.0, 52.0])),
        (make_sphere_geom(50.0), np.array([4.0, -3.0, 5.0])),
    ]
    mask = np.ones(6, dtype=bool)
    vp = 1.8

    for geom, true_pt in geoms:
        s_ids, s_pts, s_norms = default_sensors_for_geom(geom)
        b = geom_bounds_array(geom)
        assert bool(is_inside_specimen(true_pt, geom)[0]), f"True pt not inside {geom['shape']}"

        # Surface snapping diagnostic
        snap = check_surface_snapping(s_pts, s_ids, geom, tol_mm=0.5)
        assert all(r["ok"] for r in snap), f"Default sensors not snapped on {geom['shape']}: {snap}"

        # Array geometry diagnostic
        arr_d = check_array_geometry(s_pts, s_norms, geom)
        assert np.isfinite(arr_d["gdop"]) and arr_d["gdop"] < 10.0, f"Bad GDOP on {geom['shape']}: {arr_d}"

        # Surface UV mapping round-trip check
        face0 = get_faces_for_geom(geom)[0]
        p_uv, n_uv = surface_uv_to_xyz_normal(geom, face0, 30.0, 20.0)
        assert surface_distance(p_uv, geom) < 1e-6 and abs(np.linalg.norm(n_uv) - 1.0) < 1e-6

        # Synthetic 3D localization inside each geometry
        d = np.linalg.norm(s_pts - true_pt[None, :], axis=1)
        arr = d / vp
        arr -= arr.min()
        res_b = bayesian_localize_3d(arr, mask, s_pts, b, vp_range=(1.2, 2.4), n_vp=13, dx=2.5, geom=geom)
        res_n = nonlinloc_octree_single(arr, mask, s_pts, b, vp=vp, likelihood="edt", n_subdiv=450, geom=geom)
        err_b = float(np.linalg.norm(res_b["x_map"] - true_pt))
        err_n = float(np.linalg.norm(res_n["x_ml"] - true_pt))
        assert res_b["valid"] and err_b < 2.8, f"Bayesian err on {geom['shape']}: {err_b:.2f} mm"
        assert res_n["valid"] and err_n < 2.5, f"NonLinLoc err on {geom['shape']}: {err_n:.2f} mm"

        # Known-source (pencil-lead break) diagnostic
        vr = verify_known_source(true_pt, arr, mask, s_pts, geom, vp=vp)
        assert vr["valid"] and vr["err_mm"] < 2.5

        # 3D shape plot + 2D surface picker smoke test
        _ = plot_specimen_3d(s_pts, b, sensor_ids=s_ids, geom=geom, sensor_normals=s_norms, show_normals=True)
        _ = plot_surface_picker_2d(geom, face0, s_pts, s_ids, 0)
        print(f"  [PASS] {geom['label']}: Bayes err={err_b:.2f}mm, NLL err={err_n:.2f}mm, GDOP={arr_d['gdop']:.2f}")

    # Real data channel residual diagnostic
    ds = load_sample_npz(os.path.join(ROOT_DIR, "data", "sample_coal_ae.npz"))
    picks = process_dataset_picks(ds, method="aic", use_filter=False)
    res_ch = check_channel_residuals(
        picks["arrival_times_us"], ds["channel_mask"], DEFAULT_SENSORS, ["AE1", "AE2", "AE3", "AE4", "AE5", "AE6"], make_cuboid_geom()
    )
    assert res_ch["checked_events"] >= 10
    print(f"  [PASS] Real channel residual audit: checked={res_ch['checked_events']}, median={res_ch['median_res_us']:.2f} us")


if __name__ == "__main__":
    test_synthetic_ground_truth()
    test_real_data_and_plotting()
    test_specimen_geometry_and_diagnostics()
    print("\nALL VERIFICATION TESTS PASSED!")
