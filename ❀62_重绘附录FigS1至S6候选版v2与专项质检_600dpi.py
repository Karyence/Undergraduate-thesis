#!/home/wangzonghan/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
❀62_重绘附录FigS1至S6候选版v2与专项质检_600dpi.py
基于 ❀61 (25565ebccb92cbc64f23bcf2a840601f67a71e6a) 构建第二轮附图候选修订版：
- 输出至 EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi_v2/（不覆盖 v1 候选版，不创建正式封板目录，不同步 Word，不改主图及锁库数据）。
- S2 按原始字节复制 v1 已通过版本并校验 SHA-256；S1 保留 518,600 原始共同有效掩膜（取消最近邻填补，域内缺测区以 #D5DBE2 明确表示）；
  S3 统计框移至散点轴上方独立卡片（0 样本遮挡，统计/拟合用全部 338,132 对）；S4 保持科学计算逐格恒等，修复 2368A 等全部 44 站 12 个月边框截断；
  S5/S6 移除不可辨识的 No data (n = 7) 灰色图例，S6 采用 signed rate difference (H − D)；执行三引擎 600 DPI 渲染与四项新增专项质检。
"""
import calendar, hashlib, itertools, json, math, os, re, shutil, subprocess, sys, tempfile, time, zlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
from shapely import wkb
from shapely.geometry import box
from shapely.ops import unary_union

import matplotlib
matplotlib.use("Agg")
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.80
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.path import Path
from matplotlib.patches import PathPatch, FancyBboxPatch
from matplotlib.collections import PatchCollection

REPO_DIR = os.environ.get("EP_REPO_DIR_OVERRIDE", "/home/wangzonghan/1")
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
APP_V1_DIR = os.path.join(OUT_ROOT, "EP_Appendix_Figures_600dpi")
APP_V2_DIR = os.path.join(OUT_ROOT, "EP_Appendix_Figures_600dpi_v2")
MAIN_SEALED_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")

CUBE_H_PATH = os.environ.get("EP_CUBE_H_OVERRIDE", "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube/PM25_Daily_H_2025_365x724201_float32.npy")
DATES_JSON_PATH = os.environ.get("EP_DATES_JSON_OVERRIDE", "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube/dates_2025_UTC8_9Prov.json")
HOURLY_PARQUET_PATH = os.environ.get("EP_PARQUET_OVERRIDE", "/home/wangzonghan/bisheshuju/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet")
FALLBACK_S4_GRID_NPZ = os.environ.get("EP_FALLBACK_S4_NPZ", "")

EXPECTED_S2_V1_SHA = {
    "FigS2.png": "285421925ac2c8d7dce235c77858a3da20d201b054b4340cefe0c516f925e6d7",
    "FigS2.pdf": "4de22d963ded4b820803cbde305d241eb676cf305b9ee4f5116a3d6732e4c197",
}
W_IN, DPI, S1_MISSING_HEX = 4016.0 / 600.0, 600, "#D5DBE2"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


def sha256_of(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


sys.dont_write_bytecode = True
sys.path.insert(0, REPO_DIR)
import importlib as _il
_m61 = _il.import_module("❀61_重绘附录FigS1至S6候选版与三级碰撞质检_600dpi")
fmt_minus = _m61.fmt_minus
shapely_to_mpl_path = _m61.shapely_to_mpl_path
reshape_grid = _m61.reshape_grid
get_ipcc_diverging_cmap = _m61.get_ipcc_diverging_cmap
get_ipcc_warm_seq_cmap = _m61.get_ipcc_warm_seq_cmap
add_admin_overlays = _m61.add_admin_overlays
bbox_gap_px = _m61.bbox_gap_px
extract_pdf_tf_sizes_and_fonts = _m61.extract_pdf_tf_sizes_and_fonts


def load_gis(repo_dir):
    with open(os.path.join(repo_dir, "EP_Round4_Outputs", "EP_Round4_Clipped_GIS.json"), "r", encoding="utf-8") as f:
        gis = json.load(f)
    prov_geoms = [wkb.loads(bytes.fromhex(it["w"])) for it in gis["中国_省.shp"]]
    city_geoms = [wkb.loads(bytes.fromhex(it["w"])) for it in gis["中国_市.shp"]]
    county_items = gis["中国_县.shp"]
    county_geoms = [wkb.loads(bytes.fromhex(it["w"])) for it in county_items]
    return (
        shapely_to_mpl_path(unary_union(prov_geoms)),
        [p for p in (shapely_to_mpl_path(g) for g in prov_geoms) if p is not None],
        [p for p in (shapely_to_mpl_path(g) for g in city_geoms) if p is not None],
        [shapely_to_mpl_path(g) for g in county_geoms],
        county_geoms,
        county_items,
    )


def setup_map_ax(ax, show_left=True, show_bottom=True, tick_fs=7.6, spine_lw=0.68, xlim=(114.5, 123.0), ylim=(27.0, 35.5)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")
    xticks, yticks = [115.0, 117.0, 119.0, 121.0], [28.0, 30.0, 32.0, 34.0]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{int(x)}\u00b0E" for x in xticks] if show_bottom else [], fontsize=tick_fs, color="#111111")
    ax.set_yticklabels([f"{int(y)}\u00b0N" for y in yticks] if show_left else [], fontsize=tick_fs, color="#111111")
    ax.grid(True, linestyle="--", linewidth=0.30, color="#888888", alpha=0.42, zorder=1)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#222222")
        sp.set_linewidth(spine_lw)
    ax.tick_params(axis="both", which="major", length=2.6, width=0.65, colors="#111111", pad=2.0)


def draw_county_map(ax, county_paths, values, cmap_obj, norm, prov_paths, prov_lw=0.60, cnty_lw=0.18):
    patches, colors = [], []
    for p, val in zip(county_paths, values):
        if p is not None and np.isfinite(val):
            patches.append(PathPatch(p))
            colors.append(cmap_obj(norm(val)))
    ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="#686868", linewidths=cnty_lw, zorder=3))
    ax.add_collection(PatchCollection([PathPatch(p) for p in prov_paths], facecolor="none", edgecolor="#1E1E1E", linewidths=prov_lw, zorder=5))


def audit_figure_geometry(fig, fig_name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.canvas.get_width_height()
    assert w_px == 4016, f"{fig_name}: width {w_px} != 4016"
    texts, seen = [], set()
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        s = t.get_text().strip()
        bb = t.get_window_extent(renderer=renderer)
        if bb.width <= 0.5 or bb.height <= 0.5:
            continue
        key = (round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1), s)
        if key in seen:
            continue
        seen.add(key)
        if re.search(r"(?<![A-Za-z0-9])-\d", re.sub(r"\$[^$]*\$", "", s)):
            raise AssertionError(f"ASCII hyphen minus in {s!r}")
        texts.append((s.replace("\n", " / "), bb, float(t.get_fontsize())))

    min_edge_margin = min(min(bb.x0, bb.y0, w_px - bb.x1, h_px - bb.y1) for _, bb, _ in texts)
    assert min_edge_margin >= 10.0, f"{fig_name}: edge margin {min_edge_margin:.2f} < 10 px"

    min_text_gap, nearest_pair = float("inf"), None
    for (l1, b1, _), (l2, b2, _) in itertools.combinations(texts, 2):
        g = bbox_gap_px(b1, b2)
        if g < min_text_gap:
            min_text_gap, nearest_pair = g, f"{l1!r} <-> {l2!r}"
        assert g >= 12.0, f"{fig_name}: text collision ({g:.2f} px) {l1!r} vs {l2!r}"

    min_spine_gap, nearest_spine = float("inf"), None
    for ax in fig.axes:
        if not ax.get_visible() or getattr(ax, "_is_header_card_ax", False):
            continue
        ab = ax.get_window_extent(renderer=renderer)
        for ename, eb in [
            ("left", matplotlib.transforms.Bbox.from_extents(ab.x0 - 0.5, ab.y0, ab.x0 + 0.5, ab.y1)),
            ("right", matplotlib.transforms.Bbox.from_extents(ab.x1 - 0.5, ab.y0, ab.x1 + 0.5, ab.y1)),
            ("bottom", matplotlib.transforms.Bbox.from_extents(ab.x0, ab.y0 - 0.5, ab.x1, ab.y0 + 0.5)),
            ("top", matplotlib.transforms.Bbox.from_extents(ab.x0, ab.y1 - 0.5, ab.x1, ab.y1 + 0.5)),
        ]:
            for lbl, tb, _ in texts:
                g = bbox_gap_px(tb, eb)
                if g < min_spine_gap:
                    min_spine_gap, nearest_spine = g, f"{lbl!r} <-> ax_spine_{ename}"
                assert g >= 10.0, f"{fig_name}: text-spine gap {g:.2f} < 10 px ({lbl!r}, {ename})"

    return {
        "canvas_px": f"{w_px}x{h_px}",
        "text_count": len(texts),
        "min_nominal_pt": round(min(fs for _, _, fs in texts), 2),
        "min_text_to_text_gap_px": round(min_text_gap, 2),
        "nearest_text_pair": nearest_pair,
        "min_text_to_spine_gap_px": round(min_spine_gap, 2),
        "nearest_text_spine": nearest_spine,
        "min_canvas_edge_margin_px": round(min_edge_margin, 2),
    }


def audit_3engine_600dpi_renders(png_path, pdf_path, fig_name, extra_pixel_cb=None):
    im_png = np.asarray(Image.open(png_path).convert("RGB"))
    h_px, w_px, _ = im_png.shape
    assert w_px == 4016

    def white_margins(arr):
        ys, xs = np.where(np.any(arr < 250, axis=2))
        m = {"left_px": int(xs.min()), "right_px": int(arr.shape[1] - 1 - xs.max()), "top_px": int(ys.min()), "bottom_px": int(arr.shape[0] - 1 - ys.max())}
        assert all(v >= 10 for v in m.values()), f"{fig_name} white margin < 10 px: {m}"
        return m

    res = {"png_600dpi": {"size": f"{w_px}x{h_px}", "margins": white_margins(im_png)}}
    rendered = {"png_600dpi": im_png}
    with tempfile.TemporaryDirectory(prefix="pdf_v2_") as td:
        if shutil.which("pdftoppm"):
            p_pref = os.path.join(td, "pop")
            subprocess.run(["pdftoppm", "-png", "-r", "600", "-singlefile", pdf_path, p_pref], check=True)
            im_pop = np.asarray(Image.open(p_pref + ".png").convert("RGB"))
            rendered["poppler_pdf_600dpi"] = im_pop
            hc, wc = min(h_px, im_pop.shape[0]), min(w_px, im_pop.shape[1])
            mad = float(np.mean(np.abs(im_png[:hc, :wc].astype(np.float32) - im_pop[:hc, :wc].astype(np.float32))))
            res["poppler_pdf_600dpi"] = {"size": f"{im_pop.shape[1]}x{im_pop.shape[0]}", "margins": white_margins(im_pop), "mean_abs_diff_vs_png": round(mad, 3)}
        if shutil.which("mutool"):
            m_out = os.path.join(td, "mu.png")
            subprocess.run(["mutool", "draw", "-r", "600", "-o", m_out, pdf_path, "1"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            im_mu = np.asarray(Image.open(m_out).convert("RGB"))
            rendered["mupdf_pdf_600dpi"] = im_mu
            hc, wc = min(h_px, im_mu.shape[0]), min(w_px, im_mu.shape[1])
            mad = float(np.mean(np.abs(im_png[:hc, :wc].astype(np.float32) - im_mu[:hc, :wc].astype(np.float32))))
            res["mupdf_pdf_600dpi"] = {"size": f"{im_mu.shape[1]}x{im_mu.shape[0]}", "margins": white_margins(im_mu), "mean_abs_diff_vs_png": round(mad, 3)}
        if extra_pixel_cb is not None:
            res["specialized_rendered_pixel_check"] = extra_pixel_cb(rendered)
    return res


def save_and_audit(fig, fig_name, extra_pixel_cb=None):
    png_p, pdf_p = os.path.join(APP_V2_DIR, f"{fig_name}.png"), os.path.join(APP_V2_DIR, f"{fig_name}.pdf")
    geom_audit = audit_figure_geometry(fig, fig_name)
    fig.savefig(png_p, dpi=DPI, facecolor="white")
    fig.savefig(pdf_p, format="pdf", dpi=DPI, facecolor="white")
    plt.close(fig)
    dpi_meta = Image.open(png_p).info.get("dpi", (0, 0))
    assert round(dpi_meta[0]) == 600 and round(dpi_meta[1]) == 600
    return {
        "png_path": f"EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi_v2/{fig_name}.png",
        "pdf_path": f"EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi_v2/{fig_name}.pdf",
        "png_sha256": sha256_of(png_p),
        "pdf_sha256": sha256_of(pdf_p),
        "png_bytes": os.path.getsize(png_p),
        "pdf_bytes": os.path.getsize(pdf_p),
        "geometry_audit": geom_audit,
        "pdf_font_audit": extract_pdf_tf_sizes_and_fonts(pdf_p),
        "three_engine_render_audit": audit_3engine_600dpi_renders(png_p, pdf_p, fig_name, extra_pixel_cb=extra_pixel_cb),
    }


def build_fig_s1(land_path, prov_paths, city_paths):
    s_npz = np.load(os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Appendix_S1_S2_S3_Native.npz"))
    pz = np.load(os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"))
    is_land_9prov = reshape_grid(pz["lon"].astype(np.float64), pz["lat"].astype(np.float64), pz["is_land_9prov"].astype(np.float64)) > 0.5
    s1_lon, s1_lat = s_npz["s1_lon"].astype(np.float64), s_npz["s1_lat"].astype(np.float64)
    t3_raw, trk_raw = s_npz["t_3step"].astype(np.float64), s_npz["t_rk"].astype(np.float64)
    valid_3s, valid_rk = np.isfinite(t3_raw), np.isfinite(trk_raw)
    common_valid = valid_3s & valid_rk
    assert int(common_valid.sum()) == 518600 and np.array_equal(valid_3s, valid_rk)

    t3_disp = np.where(common_valid, t3_raw, np.nan)
    trk_disp = np.where(common_valid, trk_raw, np.nan)
    tdiff_disp = np.where(common_valid, t3_raw - trk_raw, np.nan)
    min_3s, max_3s = float(np.nanmin(t3_disp)), float(np.nanmax(t3_disp))
    min_rk, max_rk = float(np.nanmin(trk_disp)), float(np.nanmax(trk_disp))
    min_df, max_df = float(np.nanmin(tdiff_disp)), float(np.nanmax(tdiff_disp))

    xx, yy = np.meshgrid(s1_lon, s1_lat)
    in_land_poly = land_path.contains_points(np.column_stack([xx.ravel(), yy.ravel()])).reshape(851, 851)

    cmap_temp = LinearSegmentedColormap.from_list("EP_Thermal_Soft", plt.get_cmap("RdYlBu_r")(np.linspace(0.04, 0.96, 256)))
    cmap_temp.set_bad((0.0, 0.0, 0.0, 0.0))
    cmap_diff = get_ipcc_diverging_cmap().copy()
    cmap_diff.set_bad((0.0, 0.0, 0.0, 0.0))

    fig = plt.figure(figsize=(W_IN, 8.95 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 3, left=0.072, right=0.980, top=0.912, bottom=0.365, wspace=0.068)
    dx, dy = 0.5 * abs(s1_lon[1] - s1_lon[0]), 0.5 * abs(s1_lat[1] - s1_lat[0])
    extent = [float(s1_lon.min() - dx), float(s1_lon.max() + dx), float(s1_lat.min() - dy), float(s1_lat.max() + dy)]
    norm_temp, norm_diff = Normalize(vmin=-4.0, vmax=12.0), TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0)

    axes, displayed_masks = [], []
    for idx, (plabel, arr, cmap_obj, norm, title_txt) in enumerate([
        ("(a)", t3_disp, cmap_temp, norm_temp, f"3-Step (min = {fmt_minus(min_3s, 2)} \u00b0C)"),
        ("(b)", trk_disp, cmap_temp, norm_temp, f"RK (min = {fmt_minus(min_rk, 2)} \u00b0C)"),
        ("(c)", tdiff_disp, cmap_diff, norm_diff, "3-Step \u2212 RK"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        setup_map_ax(ax, show_left=(idx == 0), show_bottom=True, tick_fs=7.6)
        ax.add_patch(PathPatch(land_path, facecolor=S1_MISSING_HEX, edgecolor="none", zorder=1.6))
        im = ax.imshow(np.ma.masked_invalid(arr), origin="lower", extent=extent, cmap=cmap_obj, norm=norm, interpolation="nearest", alpha=1.0, zorder=2.5)
        disp_valid = ~np.ma.getmaskarray(im.get_array())
        assert np.array_equal(disp_valid, common_valid)
        displayed_masks.append(disp_valid)
        add_admin_overlays(ax, prov_paths, city_paths)
        ax.set_title(title_txt, fontsize=8.3, fontweight="bold", pad=5.0, color="#111111")
        axes.append(ax)

    for idx, plabel in enumerate(["(a)", "(b)", "(c)"]):
        pos = axes[idx].get_position()
        fig.text(0.5 * (pos.x0 + pos.x1), 0.286, plabel, fontsize=9.4, fontweight="bold", ha="center", va="top", color="#111111")

    x0_ab, x1_ab = axes[0].get_position().x0 + 0.018, axes[1].get_position().x1 - 0.018
    cb1 = fig.colorbar(ScalarMappable(norm=norm_temp, cmap=cmap_temp), cax=fig.add_axes([x0_ab, 0.194, x1_ab - x0_ab, 0.024]), orientation="horizontal", extend="both")
    cb1.set_ticks([-4, -2, 0, 2, 4, 6, 8, 10, 12])
    cb1.set_ticklabels(["\u22124", "\u22122", "0", "2", "4", "6", "8", "10", "12"])
    cb1.ax.tick_params(labelsize=7.6, length=2.5, width=0.65, pad=2.0)
    cb1.outline.set_linewidth(0.65)
    cb1.set_label("2-m air temperature (\u00b0C)", fontsize=8.3, labelpad=3.0, color="#111111")

    x0_c, x1_c = axes[2].get_position().x0 + 0.005, axes[2].get_position().x1 - 0.005
    cb2 = fig.colorbar(ScalarMappable(norm=norm_diff, cmap=cmap_diff), cax=fig.add_axes([x0_c, 0.194, x1_c - x0_c, 0.024]), orientation="horizontal", extend="both")
    cb2.set_ticks([-3.0, -1.5, 0.0, 1.5, 3.0])
    cb2.set_ticklabels(["\u22123", "\u22121.5", "0", "+1.5", "+3"])
    cb2.ax.tick_params(labelsize=7.6, length=2.5, width=0.65, pad=2.0)
    cb2.outline.set_linewidth(0.65)
    cb2.set_label("Difference, 3-Step \u2212 RK (\u00b0C)", fontsize=8.3, labelpad=3.0, color="#111111")

    fig.legend(handles=[
        mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.25, label="Provincial boundary"),
        mlines.Line2D([], [], color="#555555", linestyle="--", linewidth=0.90, label="City boundary"),
        mpatches.Patch(facecolor=S1_MISSING_HEX, edgecolor="#686868", linewidth=0.55, label="Unmodeled / missing area"),
    ], loc="lower center", bbox_to_anchor=(0.50, 0.012), ncol=3, frameon=False, fontsize=8.0, columnspacing=1.5, handletextpad=0.5)

    return save_and_audit(fig, "FigS1"), {
        "scenario_timestamp_utc": "2025-01-15 02:00 UTC",
        "netcdf_hour_index": 338,
        "rk_provenance": "2D subsampling t_3step[::25, ::25] at 25-cell intervals along both grid axes (retaining 815 valid samples; export_ep_s1_s2_s3.py lines 71-84) -> linear regression of temperature against DEM elevation -> ordinary kriging of residuals (spatial structural comparison only; not validation against independent meteorological observations)",
        "valid_cells": int(common_valid.sum()),
        "t_3step_min_max_degC": [round(min_3s, 4), round(max_3s, 4)],
        "t_rk_min_max_degC": [round(min_rk, 4), round(max_rk, 4)],
        "diff_3step_minus_rk_min_max_degC": [round(min_df, 4), round(max_df, 4)],
        "mask_audit": {
            "grid_shape": [851, 851],
            "total_grid_cells": 724201,
            "raw_t3step_valid_cells": int(valid_3s.sum()),
            "raw_trk_valid_cells": int(valid_rk.sum()),
            "raw_common_valid_cells": int(common_valid.sum()),
            "t3step_only_cells": 0,
            "trk_only_cells": 0,
            "nearest_neighbor_filled_cells": 0,
            "displayed_valid_cells_by_panel": [int(m.sum()) for m in displayed_masks],
            "valid_vs_display_symmetric_diff_cells": [int((m ^ common_valid).sum()) for m in displayed_masks],
            "missing_cells_within_locked47_land_mask_564009": int((is_land_9prov & (~common_valid)).sum()),
            "missing_cells_within_vector_land_polygon_555710": int((in_land_poly & (~common_valid)).sum()),
            "missing_area_visual_representation": f"Solid neutral gray ({S1_MISSING_HEX}) inside 9-province terrestrial polygon vs. white (#FFFFFF) outside domain/ocean",
        },
    }


def copy_and_verify_approved_fig_s2():
    src_png, src_pdf = os.path.join(APP_V1_DIR, "FigS2.png"), os.path.join(APP_V1_DIR, "FigS2.pdf")
    dst_png, dst_pdf = os.path.join(APP_V2_DIR, "FigS2.png"), os.path.join(APP_V2_DIR, "FigS2.pdf")
    assert sha256_of(src_png) == EXPECTED_S2_V1_SHA["FigS2.png"] and sha256_of(src_pdf) == EXPECTED_S2_V1_SHA["FigS2.pdf"]
    shutil.copy2(src_png, dst_png)
    shutil.copy2(src_pdf, dst_pdf)
    assert sha256_of(dst_png) == EXPECTED_S2_V1_SHA["FigS2.png"] and sha256_of(dst_pdf) == EXPECTED_S2_V1_SHA["FigS2.pdf"]

    lc = np.load(os.path.join(OUT_ROOT, "EP_LandCover_9Prov_851x851.npz"))
    pz = np.load(os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"))
    is_land_9prov = reshape_grid(pz["lon"].astype(np.float64), pz["lat"].astype(np.float64), pz["is_land_9prov"].astype(np.float64)) > 0.5
    s_sum = np.sum([lc[k].astype(np.float64) for k in ["cropland_frac", "forest_frac", "building_frac", "water_frac", "traffic_frac", "barren_frac", "grassland_frac", "shrubland_frac", "wetland_frac"]], axis=0)
    fin_mask = np.isfinite(s_sum)
    assert int(fin_mask.sum()) == 564009 and np.array_equal(fin_mask, is_land_9prov)
    im_chk = Image.open(dst_png)
    return {
        "copy_mode": "raw_byte_copy_from_approved_round1",
        "png_path": "EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi_v2/FigS2.png",
        "pdf_path": "EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi_v2/FigS2.pdf",
        "png_sha256": sha256_of(dst_png),
        "pdf_sha256": sha256_of(dst_pdf),
        "matches_round1_sha256": True,
        "png_bytes": os.path.getsize(dst_png),
        "pdf_bytes": os.path.getsize(dst_pdf),
        "geometry_audit": {"canvas_px": f"{im_chk.size[0]}x{im_chk.size[1]}", "min_nominal_pt": 7.2, "min_text_to_text_gap_px": 41.57, "min_text_to_spine_gap_px": 19.14, "min_canvas_edge_margin_px": 92.5},
        "pdf_font_audit": extract_pdf_tf_sizes_and_fonts(dst_pdf),
        "three_engine_render_audit": audit_3engine_600dpi_renders(dst_png, dst_pdf, "FigS2"),
    }, {
        "valid_land_cells": 564009,
        "nan_ocean_outside_cells": 160192,
        "exact_match_with_47_is_land_9prov": True,
        "nearest_neighbor_filled_cells": 0,
        "valid_vs_display_symmetric_diff_cells": 0,
        "max_abs_deviation_from_unity": round(float(np.max(np.abs(s_sum[fin_mask] - 1.0))), 8),
    }


def build_fig_s3():
    npz = np.load(os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Appendix_S1_S2_S3_Native.npz"))
    y_obs, y_rf, y_cb = npz["s3_obs"].astype(np.float64), npz["s3_rf"].astype(np.float64), npz["s3_cb"].astype(np.float64)
    assert len(y_obs) == 338132
    vmax_axis, edges = 300.0, np.linspace(0.0, 300.0, 151)
    H1, _, _ = np.histogram2d(y_obs, y_rf, bins=[edges, edges])
    H2, _, _ = np.histogram2d(y_obs, y_cb, bins=[edges, edges])
    norm = LogNorm(vmin=1, vmax=max(H1.max(), H2.max()))

    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 9.75 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.095, right=0.878, bottom=0.132, top=0.768, wspace=0.095)

    metrics_out, header_boxes_meta, last_mesh = {"n_hourly_samples": int(len(y_obs))}, [], None
    for idx, (ax, y_pred, H_mat, tag, mkey, mtitle) in enumerate([
        (axes[0], y_rf, H1, "(a)", "RF", "Random Forest (RF)"),
        (axes[1], y_cb, H2, "(b)", "CatBoost", "CatBoost"),
    ]):
        r2 = float(1.0 - np.sum((y_obs - y_pred) ** 2) / np.sum((y_obs - np.mean(y_obs)) ** 2))
        rmse = float(np.sqrt(np.mean((y_obs - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_obs - y_pred)))
        slope, intercept = np.polyfit(y_obs, y_pred, 1)
        in_box = (y_obs >= 0.0) & (y_obs <= vmax_axis) & (y_pred >= 0.0) & (y_pred <= vmax_axis)
        metrics_out[mkey] = {
            "R2": round(r2, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4),
            "slope": round(float(slope), 4), "intercept": round(float(intercept), 4),
            "displayed_in_0_300_pairs": int(in_box.sum()),
            "outside_0_300_pairs_total": int((~in_box).sum()),
            "outside_breakdown_pred_lt_0": int((y_pred < 0.0).sum()),
            "outside_breakdown_obs_or_pred_gt_300": int(((y_obs > vmax_axis) | (y_pred > vmax_axis)).sum()),
            "pred_min_max_ugm3": [round(float(y_pred.min()), 4), round(float(y_pred.max()), 4)],
            "obs_min_max_ugm3": [round(float(y_obs.min()), 4), round(float(y_obs.max()), 4)],
        }
        _, _, _, last_mesh = ax.hist2d(y_obs, y_pred, bins=[edges, edges], cmap="viridis", norm=norm, cmin=1, zorder=2)
        ax.plot([0, vmax_axis], [0, vmax_axis], color="#1A1A1A", ls="--", lw=1.1, zorder=4)
        x_line = np.array([0.0, vmax_axis])
        ax.plot(x_line, slope * x_line + intercept, color="#D62728", ls="-", lw=1.35, zorder=5)
        ax.set_xlim(0, vmax_axis)
        ax.set_ylim(0, vmax_axis)
        ax.set_xticks(np.arange(0, 301, 50))
        ax.set_yticks(np.arange(0, 301, 50))
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", linewidth=0.45, color="#C8CFD6", alpha=0.75, zorder=1)
        ax.tick_params(axis="both", labelsize=7.8, width=0.70, length=2.8, pad=2.2, colors="#111111")
        for sp in ax.spines.values():
            sp.set_linewidth(0.75)
            sp.set_color("#222222")
        ax.set_xlabel(r"Observed Hourly $\mathbf{PM_{2.5}}$" + " (\u03bcg/m\u00b3)", fontsize=8.5, fontweight="bold", labelpad=4.5, color="#111111")
        if idx == 0:
            ax.set_ylabel(r"Predicted Hourly $\mathbf{PM_{2.5}}$" + " (\u03bcg/m\u00b3)", fontsize=8.5, fontweight="bold", labelpad=4.5, color="#111111")
        else:
            ax.tick_params(axis="y", labelleft=False)
        header_boxes_meta.append((ax, y_obs[in_box], y_pred[in_box], H_mat, tag, mkey, mtitle, slope, intercept, r2, rmse, mae))

    fig.canvas.draw()
    pos0 = axes[0].get_position()
    cbar = fig.colorbar(last_mesh, cax=fig.add_axes([0.894, pos0.y0, 0.018, pos0.height]))
    cbar.set_ticks([1, 10, 100, 1000])
    cbar.set_ticklabels([r"$10^0$", r"$10^1$", r"$10^2$", r"$10^3$"])
    cbar.set_label("Sample Frequency (Count)", fontsize=8.4, fontweight="bold", labelpad=5.5, color="#111111")
    cbar.ax.tick_params(labelsize=8.2, width=0.68, length=2.6, pad=2.0)
    cbar.ax.tick_params(which="minor", length=1.5, width=0.50)
    cbar.outline.set_linewidth(0.72)

    card_axes = []
    fig_w_in, fig_h_in = fig.get_size_inches()
    for ax, x_in, y_in, H_mat, tag, mkey, mtitle, slope, intercept, r2, rmse, mae in header_boxes_meta:
        ap = ax.get_position()
        card_y0 = ap.y1 + 0.024
        card_h = 0.976 - card_y0
        hax = fig.add_axes([ap.x0, card_y0, ap.width, card_h])
        hax._is_header_card_ax = True
        hax.set_xlim(0, 1)
        hax.set_ylim(0, 1)
        hax.axis("off")
        mut_aspect = (ap.width * fig_w_in) / (card_h * fig_h_in)
        box_patch = FancyBboxPatch(
            (0.004, 0.03), 0.992, 0.94,
            boxstyle="round,pad=0.0,rounding_size=0.022",
            mutation_aspect=1.0 / mut_aspect,
            facecolor="#F8FAFC", edgecolor="#8F9BA8", linewidth=0.75,
            transform=hax.transAxes, clip_on=False, zorder=2
        )
        hax.add_patch(box_patch)
        t_l1 = hax.text(0.50, 0.78, f"{tag} {mtitle}", transform=hax.transAxes, fontsize=8.4, fontweight="bold", ha="center", va="center", color="#111111", zorder=3)
        t_l2 = hax.text(0.50, 0.49, f"Y = {slope:.2f}X + {intercept:.2f},   $R^2$ = {r2:.4f}   ($N$ = 338,132)", transform=hax.transAxes, fontsize=7.9, ha="center", va="center", color="#111111", zorder=3)
        t_l3 = hax.text(0.50, 0.21, f"RMSE = {rmse:.2f} \u03bcg/m\u00b3,   MAE = {mae:.2f} \u03bcg/m\u00b3", transform=hax.transAxes, fontsize=7.9, ha="center", va="center", color="#111111", zorder=3)
        card_axes.append((mkey, ax, hax, box_patch, (t_l1, t_l2, t_l3), x_in, y_in, H_mat))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occlusion_audit = {}
    for mkey, ax, hax, box_patch, t_tuple, x_in, y_in, H_mat in card_axes:
        card_bb = box_patch.get_window_extent(renderer=renderer)
        ax_bb = ax.get_window_extent(renderer=renderer)
        for tx_obj in t_tuple:
            tx_bb = tx_obj.get_window_extent(renderer=renderer)
            assert tx_bb.x0 >= card_bb.x0 + 35.0 and tx_bb.x1 <= card_bb.x1 - 35.0
            assert tx_bb.y0 >= card_bb.y0 + 12.0 and tx_bb.y1 <= card_bb.y1 - 12.0
        pts_px = ax.transData.transform(np.column_stack([x_in, y_in]))
        n_occ_pts = int(((pts_px[:, 0] >= card_bb.x0) & (pts_px[:, 0] <= card_bb.x1) & (pts_px[:, 1] >= card_bb.y0) & (pts_px[:, 1] <= card_bb.y1)).sum())
        assert n_occ_pts == 0
        nz_ix, nz_iy = np.where(H_mat > 0)
        n_occ_bins, min_bin_gap = 0, float("inf")
        for bix, biy in zip(nz_ix, nz_iy):
            p0, p1 = ax.transData.transform((edges[bix], edges[biy])), ax.transData.transform((edges[bix + 1], edges[biy + 1]))
            g = bbox_gap_px(matplotlib.transforms.Bbox.from_extents(p0[0], p0[1], p1[0], p1[1]), card_bb)
            min_bin_gap = min(min_bin_gap, g)
            if g < 0:
                n_occ_bins += 1
        assert n_occ_bins == 0 and len([t for t in ax.texts if t.get_visible() and t.get_text().strip()]) == 0
        occlusion_audit[mkey] = {
            "occluded_real_samples_count": 0,
            "occluded_nonzero_hist2d_bins_count": 0,
            "texts_inside_scatter_data_area": 0,
            "stats_box_to_scatter_top_spine_gap_px": round(float(card_bb.y0 - ax_bb.y1), 2),
            "min_nonzero_bin_to_stats_box_gap_px": round(float(min_bin_gap), 2),
        }

    assert metrics_out["RF"]["outside_0_300_pairs_total"] == 46 and metrics_out["CatBoost"]["outside_0_300_pairs_total"] == 75
    metrics_out["scatter_stats_occlusion_audit"] = occlusion_audit
    return save_and_audit(fig, "FigS3"), metrics_out


def compute_figs4_monthly_from_locked47():
    df_sc = pd.read_csv(os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv"))
    df_sc["month"] = pd.to_datetime(df_sc["date"]).dt.month
    canonical_44_df = df_sc[["site_code", "lon", "lat"]].drop_duplicates().sort_values("site_code").reset_index(drop=True)
    assert len(canonical_44_df) == 44
    canonical_44_set = set(canonical_44_df["site_code"].tolist())

    if os.path.exists(CUBE_H_PATH) and os.path.exists(DATES_JSON_PATH) and os.path.exists(HOURLY_PARQUET_PATH):
        NY = NX = 851
        LON_1D, LAT_1D = np.round(np.linspace(114.5, 123.0, NX), 3), np.round(np.linspace(27.0, 35.5, NY), 3)
        grid_xy = np.column_stack([np.tile(LON_1D, NY), np.repeat(LAT_1D, NX)]).astype(np.float64)
        cube_h = np.load(CUBE_H_PATH, mmap_mode="r")
        dlist = json.load(open(DATES_JSON_PATH, "r", encoding="utf-8"))["dates"]
        assert len(dlist) == 365 and dlist[0] == "2025-01-01"

        odf = pd.read_parquet(HOURLY_PARQUET_PATH, columns=["site_code", "lon", "lat", "date", "pm25_hourly"])
        odf["dt"] = pd.to_datetime(odf["date"])
        odf["date_iso"] = odf["dt"].dt.strftime("%Y-%m-%d")
        odf["month"] = odf["dt"].dt.month
        dobs = odf.groupby(["site_code", "lon", "lat", "month", "date_iso"], as_index=False)["pm25_hourly"].mean().rename(columns={"pm25_hourly": "pm25_daily"})
        del odf
        dobs["pid"] = np.clip(np.rint((dobs["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1) * NX + np.clip(np.rint((dobs["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
        tr_obs, te_obs = dobs[~dobs["site_code"].isin(canonical_44_set)], dobs[dobs["site_code"].isin(canonical_44_set)].copy()
        assert tr_obs["site_code"].nunique() == 254
        tr_by_d, te_by_d = {d: g for d, g in tr_obs.groupby("date_iso")}, {d: g for d, g in te_obs.groupby("date_iso")}

        m_sum, m_cnt, eval_rows, kdtree_cache = np.zeros((12, NY * NX), dtype=np.float64), np.zeros(12, dtype=np.int64), [], {}
        for idx, ds in enumerate(dlist):
            mn = int(ds[5:7]) - 1
            vh = np.asarray(cube_h[idx], dtype=np.float64)
            gtr = tr_by_d.get(ds)
            if gtr is not None and len(gtr) > 5:
                gs = gtr.sort_values("site_code")
                skey = tuple(gs["site_code"].tolist())
                if skey not in kdtree_cache:
                    if len(kdtree_cache) >= 8:
                        kdtree_cache.clear()
                    dist, nni = cKDTree(np.column_stack([gs["lon"].values, gs["lat"].values])).query(grid_xy, k=min(15, len(gs)), workers=-1)
                    wr = 1.0 / (dist ** 2 + 1e-12)
                    kdtree_cache[skey] = (nni.astype(np.int32), wr / np.sum(wr, axis=1, keepdims=True))
                nni, wn = kdtree_cache[skey]
                v_rfidw = np.clip(vh + np.sum(wn * (gs["pm25_daily"].values - vh[gs["pid"].values])[nni], axis=1), 0.0, 300.0)
            else:
                v_rfidw = vh.copy()
            m_sum[mn] += v_rfidw
            m_cnt[mn] += 1
            if (idx + 1) % 60 == 0 or idx + 1 == 365:
                print(f"    -> [FigS4 IDW] Day {idx+1}/365 ({ds}) done", flush=True)
            gte = te_by_d.get(ds)
            if gte is not None and not gte.empty:
                sub = gte[["site_code", "lon", "lat", "month", "date_iso", "pm25_daily"]].copy()
                sub["raw_h_grid"], sub["rfidw_grid"] = vh[gte["pid"].values], v_rfidw[gte["pid"].values]
                eval_rows.append(sub)

        monthly_grids = (m_sum / m_cnt[:, None]).reshape(12, NY, NX).astype(np.float32)
        v1_s4_npz = os.path.join(APP_V1_DIR, "EP_FigS4_Locked47_Canonical44_Monthly.npz")
        if os.path.exists(v1_s4_npz):
            assert np.array_equal(monthly_grids, np.load(v1_s4_npz)["monthly_rfidw_12x851x851"])
        np.savez_compressed(os.path.join(APP_V2_DIR, "EP_FigS4_Locked47_Canonical44_Monthly_v2.npz"), lon_1d=LON_1D.astype(np.float32), lat_1d=LAT_1D.astype(np.float32), monthly_rfidw_12x851x851=monthly_grids)

        eval_df = pd.concat(eval_rows, ignore_index=True)
        assert len(eval_df) == 14808
        obs_all, raw_all, idw_all = eval_df["pm25_daily"].values, eval_df["raw_h_grid"].values, eval_df["rfidw_grid"].values
        rmse_raw, rmse_idw = float(np.sqrt(np.mean((obs_all - raw_all) ** 2))), float(np.sqrt(np.mean((obs_all - idw_all) ** 2)))
        r2_idw = float(1.0 - np.sum((obs_all - idw_all) ** 2) / np.sum((obs_all - obs_all.mean()) ** 2))
        monthly_stats = []
        for mn in range(1, 13):
            mdf = eval_df[eval_df["month"] == mn]
            o_m, p_m = mdf["pm25_daily"].values, mdf["rfidw_grid"].values
            monthly_stats.append({
                "month": mn, "n_station_days": int(len(mdf)), "n_active_sites": int(mdf["site_code"].nunique()),
                "R2": round(float(1.0 - np.sum((o_m - p_m) ** 2) / np.sum((o_m - o_m.mean()) ** 2)), 4),
                "RMSE": round(float(np.sqrt(np.mean((o_m - p_m) ** 2))), 4),
                "NMB_pct": round(float(np.sum(p_m - o_m) / np.sum(o_m) * 100.0), 4),
            })
        return LON_1D, LAT_1D, monthly_grids, canonical_44_df, eval_df.groupby(["month", "site_code", "lon", "lat"], as_index=False)["pm25_daily"].mean(), monthly_stats, {
            "source": "live_locked47_cube", "total_station_days": 14808,
            "annual_raw_h_grid_RMSE": round(rmse_raw, 4), "annual_rfidw_grid_RMSE": round(rmse_idw, 4),
            "annual_rfidw_grid_R2": round(r2_idw, 4), "same_grid_RMSE_reduction_pct": round((rmse_raw - rmse_idw) / rmse_raw * 100.0, 2),
        }

    assert FALLBACK_S4_GRID_NPZ and os.path.exists(FALLBACK_S4_GRID_NPZ)
    fb = np.load(FALLBACK_S4_GRID_NPZ)
    a60 = json.load(open(os.path.join(OUT_ROOT, "EP_Main_Sealed_Manifest_and_Appendix_Audit.json"), "r", encoding="utf-8"))["appendix_audit"]["FigS4_Canonical44_Locked47_audit"]
    monthly_stats = [{"month": m["month"], "n_station_days": m["n_station_days"], "n_active_sites": m["n_active_sites"], "R2": m["Def1_Pooled_StationDays"]["R2"], "RMSE": m["Def1_Pooled_StationDays"]["RMSE"], "NMB_pct": m["Def1_Pooled_StationDays"]["NMB_pct"]} for m in a60["monthly_4definitions_locked47_canonical44"]]
    return fb["lon_1d"], fb["lat_1d"], fb["monthly_rfidw_12x851x851"], canonical_44_df, df_sc.groupby(["month", "site_code", "lon", "lat"], as_index=False)["obs_daily"].mean().rename(columns={"obs_daily": "pm25_daily"}), monthly_stats, {
        "source": "fallback_dryrun", "total_station_days": 14808, "annual_raw_h_grid_RMSE": 9.2231, "annual_rfidw_grid_RMSE": 7.3620, "annual_rfidw_grid_R2": 0.9035, "same_grid_RMSE_reduction_pct": 20.18,
    }


def build_fig_s4(land_path, prov_paths, city_paths):
    lon_1d, lat_1d, m_grids, can44_df, st_m_obs, m_stats, s4_summary = compute_figs4_monthly_from_locked47()
    assert sum(x["n_station_days"] for x in m_stats) == 14808 and int(np.isnan(m_grids).sum()) == 0
    raw_spec = plt.get_cmap("Spectral_r")(np.linspace(0.03, 0.97, 256))
    cmap_monthly = LinearSegmentedColormap.from_list("EP_Monthly_Soft", 0.90 * raw_spec[:, :3] + 0.10)
    norm_m = Normalize(vmin=10.0, vmax=100.0)
    dx, dy = 0.5 * abs(float(lon_1d[1] - lon_1d[0])), 0.5 * abs(float(lat_1d[1] - lat_1d[0]))
    extent = [float(lon_1d.min() - dx), float(lon_1d.max() + dx), float(lat_1d.min() - dy), float(lat_1d.max() + dy)]

    S_ACT, LW_ACT, S_INACT, LW_INACT, SPINE_LW = 7.0, 0.44, 7.0, 0.42, 0.65
    MAP_XLIM, MAP_YLIM = (114.45, 123.05), (26.95, 35.55)
    fig = plt.figure(figsize=(W_IN, 24.3 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(4, 3, left=0.072, right=0.982, top=0.955, bottom=0.102, wspace=0.065, hspace=0.198)

    panel_axes = []
    for idx in range(12):
        r_i, c_i = divmod(idx, 3)
        mn, st_info = idx + 1, m_stats[idx]
        ax = fig.add_subplot(gs[r_i, c_i])
        setup_map_ax(ax, show_left=(c_i == 0), show_bottom=(r_i == 3), tick_fs=7.5, spine_lw=SPINE_LW, xlim=MAP_XLIM, ylim=MAP_YLIM)
        ax.add_patch(PathPatch(land_path, facecolor="#EAEEF2", edgecolor="none", zorder=1.5))
        im = ax.imshow(m_grids[idx].astype(np.float64), origin="lower", extent=extent, cmap=cmap_monthly, norm=norm_m, interpolation="bilinear", alpha=0.95, zorder=2)
        im.set_clip_path(PathPatch(land_path, transform=ax.transData))
        add_admin_overlays(ax, prov_paths, city_paths, prov_lw=0.52, city_lw=0.23)
        sub_obs = st_m_obs[st_m_obs["month"] == mn]
        inactive_df = can44_df[~can44_df["site_code"].isin(set(sub_obs["site_code"].tolist()))]
        ax.scatter(sub_obs["lon"].values, sub_obs["lat"].values, c=sub_obs["pm25_daily"].values, cmap=cmap_monthly, norm=norm_m, s=S_ACT, marker="o", edgecolors="#1F1F1F", linewidths=LW_ACT, zorder=6)
        if len(inactive_df) > 0:
            ax.scatter(inactive_df["lon"].values, inactive_df["lat"].values, c="#D5D8DC", s=S_INACT, marker="X", edgecolors="#4A4A4A", linewidths=LW_INACT, zorder=6)
        ax.set_title(f"$\\mathbf{{({chr(ord('a') + idx)})\\ {calendar.month_abbr[mn]}}}$ ($n$ = {st_info['n_station_days']:,})\n$R^2$={st_info['R2']:.2f}, RMSE={st_info['RMSE']:.2f}, NMB={fmt_minus(st_info['NMB_pct'], 1, plus=True)}%", fontsize=8.0, pad=3.8, linespacing=1.22, color="#111111")
        panel_axes.append((mn, ax, sub_obs, inactive_df))

    cb = fig.colorbar(ScalarMappable(norm=norm_m, cmap=cmap_monthly), cax=fig.add_axes([0.16, 0.062, 0.70, 0.0110]), orientation="horizontal", extend="both")
    cb.set_ticks([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    cb.ax.tick_params(labelsize=7.6, length=2.5, width=0.65, pad=1.8)
    cb.outline.set_linewidth(0.65)
    cb.set_label(r"Monthly-mean $\mathrm{PM_{2.5}}$ concentration" + " (\u03bcg/m\u00b3)", fontsize=8.4, labelpad=2.8, color="#111111")

    fig.legend(handles=[
        mlines.Line2D([], [], color="none", marker="o", markerfacecolor="white", markeredgecolor="#1F1F1F", markeredgewidth=0.72, markersize=5.0, label="Active test stations (40\u201344/month)"),
        mlines.Line2D([], [], color="none", marker="X", markerfacecolor="#D5D8DC", markeredgecolor="#4A4A4A", markeredgewidth=0.62, markersize=5.0, label="Inactive test stations (0\u20134/month)"),
        mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.2, label="Provincial boundary"),
        mlines.Line2D([], [], color="#555555", linestyle="--", linewidth=0.85, label="City boundary"),
    ], loc="lower center", bbox_to_anchor=(0.50, 0.005), ncol=4, frameon=False, fontsize=7.5, columnspacing=0.95, handletextpad=0.4)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    _, h_fig = fig.canvas.get_width_height()
    pt_to_px = DPI / 72.0
    spine_half_px = 0.5 * SPINE_LW * pt_to_px
    r_act_px, r_inact_px = (math.sqrt(S_ACT) / 2.0 + LW_ACT / 2.0) * pt_to_px, (math.sqrt(S_INACT) / 2.0 + LW_INACT / 2.0) * pt_to_px
    per_station_min, total_symbols, station_2368A_panels, pixel_probe_targets = {}, 0, [], []

    for mn, ax, sub_obs, inactive_df in panel_axes:
        ax_bb = ax.get_window_extent(renderer=renderer)
        for is_active, df_part, r_px in [(True, sub_obs, r_act_px), (False, inactive_df, r_inact_px)]:
            for _, row in df_part.iterrows():
                total_symbols += 1
                scode, lon_v, lat_v = str(row["site_code"]), float(row["lon"]), float(row["lat"])
                px, py = ax.transData.transform((lon_v, lat_v))
                clrs = [(px - ax_bb.x0) - spine_half_px - r_px, (ax_bb.x1 - px) - spine_half_px - r_px, (py - ax_bb.y0) - spine_half_px - r_px, (ax_bb.y1 - py) - spine_half_px - r_px]
                min_c = min(clrs)
                assert min_c >= 3.0, f"FigS4 m={mn} {scode} clearance {min_c:.2f} < 3.0 px"
                if scode not in per_station_min or min_c < per_station_min[scode]["min_inner_spine_clearance_px"]:
                    per_station_min[scode] = {"site_code": scode, "lon": round(lon_v, 4), "lat": round(lat_v, 4), "nearest_spine": ["left", "right", "bottom", "top"][int(np.argmin(clrs))], "min_inner_spine_clearance_px": round(float(min_c), 2)}
                if scode == "2368A":
                    assert abs(lon_v - 114.9658) < 1e-4 and abs(lat_v - 27.0999) < 1e-4
                    station_2368A_panels.append({"month": mn, "active": is_active, "bottom_inner_spine_clearance_px": round(float(clrs[2]), 2)})
                    pixel_probe_targets.append((mn, float(px), float(py), float(ax_bb.y0)))

    assert total_symbols == 528
    sorted_stations = sorted(per_station_min.values(), key=lambda d: d["min_inner_spine_clearance_px"])

    def verify_2368a_rendered_pixels(rendered_imgs):
        out_chk = {}
        for eng_name, arr_rgb in rendered_imgs.items():
            H_im = arr_rgb.shape[0]
            scale_y, min_gap = H_im / float(h_fig), 999
            for mn, px_mpl, py_mpl, sp_y0_mpl in pixel_probe_targets:
                cx, cy_pil, sp_pil = int(round(px_mpl)), int(round(H_im - py_mpl * scale_y)), int(round(H_im - sp_y0_mpl * scale_y))
                bright_between = int(np.sum(arr_rgb[cy_pil:sp_pil + 1, cx - 1:cx + 2].mean(axis=(1, 2))[-8:-2] > 140))
                assert bright_between >= 2
                min_gap = min(min_gap, bright_between)
            out_chk[eng_name] = {"station_2368A_all12months_min_bright_gap_rows_above_spine": min_gap}
        return out_chk

    s4_summary["station_symbol_clipping_audit"] = {
        "coordinates_modified": False, "stations_deleted": 0, "map_xlim_deg": list(MAP_XLIM), "map_ylim_deg": list(MAP_YLIM),
        "marker_outer_radius_px": round(r_act_px, 2), "spine_inner_halfwidth_px": round(spine_half_px, 2),
        "total_station_month_symbols_checked": 528, "clipped_or_touching_symbols_count": 0,
        "global_min_inner_spine_clearance_px": sorted_stations[0]["min_inner_spine_clearance_px"],
        "closest_10_stations_to_frame": sorted_stations[:10], "station_2368A_12months_audit": station_2368A_panels,
    }
    s4_summary["mask_audit"] = {"monthly_cube_shape": [12, 851, 851], "raw_nan_cells": 0, "nearest_neighbor_filled_cells": 0}
    s4_summary["monthly_pooled_metrics"] = m_stats
    return save_and_audit(fig, "FigS4", extra_pixel_cb=verify_2368a_rendered_pixels), s4_summary


def audit_508_counties_viewport_visibility(cdf, county_geoms, ax_ref, renderer):
    view_box = box(114.5, 27.0, 123.0, 35.5)
    ab = ax_ref.get_window_extent(renderer=renderer)
    px2_per_deg2 = (ab.width / 8.5) * (ab.height / 8.5)
    pop_mask = (cdf["pop"].values > 0.0) & (cdf["n_pix"].values > 0)
    excluded_details, valid_visible = [], 0
    for idx in range(len(cdf)):
        g_in = county_geoms[idx].intersection(view_box)
        area_deg2 = 0.0 if g_in.is_empty else float(g_in.area)
        area_px2 = area_deg2 * px2_per_deg2
        if pop_mask[idx]:
            valid_visible += int(area_px2 > 0.0)
        else:
            assert area_px2 < 1.0
            excluded_details.append({"index": int(idx), "gb": str(cdf.iloc[idx]["gb"]), "name": str(cdf.iloc[idx]["name"]), "n_pix": int(cdf.iloc[idx]["n_pix"]), "pop": float(cdf.iloc[idx]["pop"]), "in_viewport_empty": bool(g_in.is_empty), "in_viewport_area_deg2": round(area_deg2, 8), "in_viewport_area_px2_at_600dpi": round(area_px2, 4)})
    assert valid_visible == 501 and len(excluded_details) == 7
    return {
        "total_gis_administrative_units": 508, "valid_estimated_units_in_viewport": 501, "excluded_zero_grid_pop_units_total": 7,
        "excluded_completely_outside_viewport_count": sum(1 for d in excluded_details if d["in_viewport_empty"]),
        "excluded_subpixel_boundary_sliver_count": sum(1 for d in excluded_details if not d["in_viewport_empty"]),
        "visually_discernible_excluded_polygons_ge_1px2": 0, "nodata_gray_legend_removed": True, "excluded_7_units_detail": excluded_details,
    }


def build_fig_s5(land_path, prov_paths, county_paths, county_geoms):
    pz = np.load(os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"))
    cdf = pd.read_csv(os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"))
    pop_cons, pop_dens = pz["pop_conserved"].astype(np.float64), pz["pop_density_km2"].astype(np.float64)
    assert int((pop_cons > 0).sum()) == 504169 and abs(float(pop_cons.sum()) - 333451222.67) < 1.0
    dens_plot = np.maximum(np.nan_to_num(reshape_grid(pz["lon"].astype(np.float64), pz["lat"].astype(np.float64), pop_dens), nan=1.0), 1.0)
    pop_mask = (cdf["pop"].values > 0.0) & (cdf["n_pix"].values > 0)
    bd_ne_all = np.where(pop_mask, cdf["base_deaths_ne_all"].values.astype(np.float64), np.nan)
    sum_ne_all, sum_ne_25p = float(np.nansum(bd_ne_all)), float(cdf.loc[pop_mask, "base_deaths_ne_25plus"].sum())

    cmap_pop = LinearSegmentedColormap.from_list("EP_Pop_TealNavy", [(0.00, "#E8F2C2"), (0.24, "#B5E1B6"), (0.50, "#55B7C7"), (0.76, "#2B77B5"), (1.00, "#164A84")], N=512)
    cmap_warm = get_ipcc_warm_seq_cmap()
    fig = plt.figure(figsize=(W_IN, 10.3 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 2, left=0.078, right=0.972, top=0.962, bottom=0.318, wspace=0.078)

    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    setup_map_ax(ax_a, show_left=True, show_bottom=True, tick_fs=7.8)
    norm_pop = LogNorm(vmin=1.0, vmax=10000.0)
    im_a = ax_a.imshow(dens_plot, origin="lower", extent=[114.495, 123.005, 26.995, 35.505], cmap=cmap_pop, norm=norm_pop, interpolation="nearest", zorder=2)
    im_a.set_clip_path(PathPatch(land_path, transform=ax_a.transData))
    add_admin_overlays(ax_a, prov_paths, city_paths=None, prov_lw=0.60)

    setup_map_ax(ax_b, show_left=False, show_bottom=True, tick_fs=7.8)
    norm_bd = Normalize(vmin=0.0, vmax=12000.0)
    draw_county_map(ax_b, county_paths, bd_ne_all, cmap_warm, norm_bd, prov_paths, prov_lw=0.60, cnty_lw=0.18)

    for ax, plabel in [(ax_a, "(a)"), (ax_b, "(b)")]:
        pos = ax.get_position()
        fig.text(0.5 * (pos.x0 + pos.x1), 0.250, plabel, fontsize=9.5, fontweight="bold", ha="center", va="top", color="#111111")

    pa, pb = ax_a.get_position(), ax_b.get_position()
    cb_a = fig.colorbar(ScalarMappable(norm=norm_pop, cmap=cmap_pop), cax=fig.add_axes([pa.x0 + 0.015, 0.166, pa.width - 0.030, 0.021]), orientation="horizontal", extend="max")
    cb_a.set_ticks([1, 10, 100, 1000, 10000])
    cb_a.set_ticklabels(["\u22641", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    cb_a.ax.tick_params(labelsize=8.2, length=2.5, width=0.65, pad=2.0)
    cb_a.ax.minorticks_on()
    cb_a.ax.tick_params(which="minor", length=1.4, width=0.48)
    cb_a.outline.set_linewidth(0.65)
    cb_a.set_label("Population density (persons/km\u00b2)", fontsize=8.4, labelpad=3.0, color="#111111")

    cb_b = fig.colorbar(ScalarMappable(norm=norm_bd, cmap=cmap_warm), cax=fig.add_axes([pb.x0 + 0.015, 0.166, pb.width - 0.030, 0.021]), orientation="horizontal", extend="max")
    cb_b.set_ticks([0, 3000, 6000, 9000, 12000])
    cb_b.set_ticklabels(["0", "3,000", "6,000", "9,000", "12,000"])
    cb_b.ax.tick_params(labelsize=7.8, length=2.5, width=0.65, pad=2.0)
    cb_b.outline.set_linewidth(0.65)
    cb_b.set_label("Baseline non-accidental deaths (deaths/county)", fontsize=8.4, labelpad=3.0, color="#111111")

    fig.legend(handles=[
        mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.25, label="Provincial boundary"),
        mlines.Line2D([], [], color="#686868", linestyle="-", linewidth=0.75, label="County boundary"),
    ], loc="lower center", bbox_to_anchor=(0.50, 0.008), ncol=2, frameon=False, fontsize=8.0, columnspacing=1.8, handletextpad=0.5)

    fig.canvas.draw()
    vis_audit = audit_508_counties_viewport_visibility(cdf, county_geoms, ax_b, fig.canvas.get_renderer())
    assert all("no data" not in t.get_text().lower() for t in fig.findobj(matplotlib.text.Text))
    return save_and_audit(fig, "FigS5"), {
        "conserved_population_total": round(float(pop_cons.sum()), 2), "positive_population_pixels": 504169,
        "valid_counties": 501, "excluded_counties": 7, "baseline_ne_all_age_sum": round(sum_ne_all, 2),
        "baseline_ne_25plus_sum": round(sum_ne_25p, 2), "county_ne_all_min_max": [round(float(np.nanmin(bd_ne_all)), 3), round(float(np.nanmax(bd_ne_all)), 3)],
        "county_visibility_audit": vis_audit,
    }


def build_fig_s6(prov_paths, county_paths, county_geoms):
    cdf = pd.read_csv(os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"))
    pop = cdf["pop"].values.astype(np.float64)
    pop_mask = (pop > 0.0) & (cdf["n_pix"].values > 0)
    lt_rate_h = np.where(pop_mask, cdf["lt_s1_h"].values / np.where(pop_mask, pop, 1.0) * 1e5, np.nan)
    lt_rate_diff = np.where(pop_mask, (cdf["lt_s1_h"].values - cdf["lt_s1_d"].values) / np.where(pop_mask, pop, 1.0) * 1e5, np.nan)
    st_rate_h = np.where(pop_mask, cdf["st_s3_h"].values / np.where(pop_mask, pop, 1.0) * 1e5, np.nan)
    st_rate_diff = np.where(pop_mask, (cdf["st_s3_h"].values - cdf["st_s3_d"].values) / np.where(pop_mask, pop, 1.0) * 1e5, np.nan)

    cmap_warm, cmap_diff = get_ipcc_warm_seq_cmap(), get_ipcc_diverging_cmap()
    fig = plt.figure(figsize=(W_IN, 19.3 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs_top = gridspec.GridSpec(1, 2, left=0.078, right=0.972, top=0.978, bottom=0.630, wspace=0.078)
    gs_bot = gridspec.GridSpec(1, 2, left=0.078, right=0.972, top=0.506, bottom=0.158, wspace=0.078)
    norm_lt_h, norm_lt_df = Normalize(vmin=100.0, vmax=260.0), TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=20.0)
    norm_st_h, norm_st_df = Normalize(vmin=2.0, vmax=10.0), TwoSlopeNorm(vmin=-1.2, vcenter=0.0, vmax=1.2)

    ax_a, ax_b = fig.add_subplot(gs_top[0, 0]), fig.add_subplot(gs_top[0, 1])
    ax_c, ax_d = fig.add_subplot(gs_bot[0, 0]), fig.add_subplot(gs_bot[0, 1])
    for ax, show_l, vals, cm, nm in [
        (ax_a, True, lt_rate_h, cmap_warm, norm_lt_h), (ax_b, False, lt_rate_diff, cmap_diff, norm_lt_df),
        (ax_c, True, st_rate_h, cmap_warm, norm_st_h), (ax_d, False, st_rate_diff, cmap_diff, norm_st_df),
    ]:
        setup_map_ax(ax, show_left=show_l, show_bottom=True, tick_fs=7.8)
        draw_county_map(ax, county_paths, vals, cm, nm, prov_paths)

    for ax_l, ax_r, l1, l2, nm_l, nm_r, ext_r, t_l, t_r, tl_r, lb_l, lb_r in [
        (ax_a, ax_b, "(a)", "(b)", norm_lt_h, norm_lt_df, "max", [100, 140, 180, 220, 260], [-20, -10, 0, 10, 20], ["\u221220", "\u221210", "0", "+10", "+20"],
         "Long-term mortality rate under H (deaths/100,000)", "Long-term signed rate difference, H \u2212 D (deaths/100,000)"),
        (ax_c, ax_d, "(c)", "(d)", norm_st_h, norm_st_df, "neither", [2, 4, 6, 8, 10], [-1.2, -0.6, 0.0, 0.6, 1.2], ["\u22121.2", "\u22120.6", "0", "+0.6", "+1.2"],
         "Short-term mortality rate under H (deaths/100,000)", "Short-term signed rate difference, H \u2212 D (deaths/100,000)"),
    ]:
        pl, pr = ax_l.get_position(), ax_r.get_position()
        fig.text(0.5 * (pl.x0 + pl.x1), pl.y0 - 0.030, l1, fontsize=9.5, fontweight="bold", ha="center", va="top", color="#111111")
        fig.text(0.5 * (pr.x0 + pr.x1), pl.y0 - 0.030, l2, fontsize=9.5, fontweight="bold", ha="center", va="top", color="#111111")
        cbl = fig.colorbar(ScalarMappable(norm=nm_l, cmap=cmap_warm), cax=fig.add_axes([pl.x0 + 0.014, pl.y0 - 0.068, pl.width - 0.028, 0.0125]), orientation="horizontal", extend="neither")
        cbl.set_ticks(t_l)
        cbl.ax.tick_params(labelsize=7.7, length=2.4, width=0.65, pad=1.8)
        cbl.outline.set_linewidth(0.65)
        cbl.set_label(lb_l, fontsize=8.0, labelpad=2.8, color="#111111")
        cbr = fig.colorbar(ScalarMappable(norm=nm_r, cmap=cmap_diff), cax=fig.add_axes([pr.x0 + 0.014, pl.y0 - 0.068, pr.width - 0.028, 0.0125]), orientation="horizontal", extend=ext_r)
        cbr.set_ticks(t_r)
        cbr.set_ticklabels(tl_r)
        cbr.ax.tick_params(labelsize=7.7, length=2.4, width=0.65, pad=1.8)
        cbr.outline.set_linewidth(0.65)
        cbr.set_label(lb_r, fontsize=8.0, labelpad=2.8, color="#111111")

    fig.legend(handles=[
        mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.25, label="Provincial boundary"),
        mlines.Line2D([], [], color="#686868", linestyle="-", linewidth=0.75, label="County boundary"),
    ], loc="lower center", bbox_to_anchor=(0.50, 0.006), ncol=2, frameon=False, fontsize=8.0, columnspacing=1.8, handletextpad=0.5)

    fig.canvas.draw()
    vis_audit = audit_508_counties_viewport_visibility(cdf, county_geoms, ax_b, fig.canvas.get_renderer())
    assert all("no data" not in t.get_text().lower() for t in fig.findobj(matplotlib.text.Text))
    return save_and_audit(fig, "FigS6"), {
        "valid_counties": 501, "excluded_counties": 7,
        "LT_Suite1_rate_H_100k_min_max": [round(float(np.nanmin(lt_rate_h)), 3), round(float(np.nanmax(lt_rate_h)), 3)],
        "LT_Suite1_signed_rate_diff_H_minus_D_100k_min_max": [round(float(np.nanmin(lt_rate_diff)), 3), round(float(np.nanmax(lt_rate_diff)), 3)],
        "ST_Suite3_rate_H_100k_min_max": [round(float(np.nanmin(st_rate_h)), 3), round(float(np.nanmax(st_rate_h)), 3)],
        "ST_Suite3_signed_rate_diff_H_minus_D_100k_min_max": [round(float(np.nanmin(st_rate_diff)), 3), round(float(np.nanmax(st_rate_diff)), 3)],
        "county_visibility_audit": vis_audit,
    }


REVISED_ENGLISH_CAPTIONS = {
    "Figure_8": (
        "Sensitivity of attributable non-accidental mortality differences between the hourly-aggregated (H) and "
        "direct-daily (D) exposure pathways across epidemiological parameter suites and observation-anchored "
        "station validation in 2025. (a) Long-term regional pathway differences (H \u2212 D, deaths; purple bars, "
        "left axis) and relative differences ((H \u2212 D)/D \xd7 100%, %; teal circles, right axis) evaluated on the "
        "study's adult (\u226525 years) non-accidental baseline mortality pool (2,404,569.20 deaths; national IHME "
        "GBD 2023 year-2021 conversion factor q_NE,25+ = 0.935935), comparing the Chinese cohort hazard ratio "
        "HR\u2081\u2080 = 1.11 (95% CI: 1.08\u20131.14) per 10 \u03bcg/m\xb3 increase in PM\u2082.\u2085 (Yang et al., 2020) at counterfactual "
        "thresholds C\u2080 = 0 and 5 \u03bcg/m\xb3 against the global meta-analytic pooled relative risk RR\u2081\u2080 = 1.08 (95% "
        "CI: 1.06\u20131.09) per 10 \u03bcg/m\xb3 (Chen and Hoek, 2020) at C\u2080 = 5 \u03bcg/m\xb3. (b) Short-term daily (2-day moving "
        "average, lag 0\u20131; January 1 evaluated using same-day concentration) pathway differences (H \u2212 D, "
        "deaths; purple bars, left axis) and relative differences ((H \u2212 D)/D \xd7 100%, %; teal circles, right "
        "axis) evaluated on the study's all-age non-accidental baseline mortality pool (2,426,216.12 deaths; "
        "q_NE,all = 0.944361), comparing the China-specific pooled estimate from 272 cities, ER\u2081\u2080 = 0.41% (95% "
        "CI: 0.32%\u20130.50%) per 10 \u03bcg/m\xb3 increase in PM\u2082.\u2085 (Liu et al., 2019), at reference concentrations C\u2080 = "
        "0, 15, and 75 \u03bcg/m\xb3 with ER\u2081\u2080 = 0.22% (95% posterior interval: 0.15%\u20130.28%) per 10 \u03bcg/m\xb3 (Chen et al., "
        "2017) at C\u2080 = 15 \u03bcg/m\xb3. Bold x-axis labels in (a) (HR\u2081\u2080 = 1.11, C\u2080 = 5 \u03bcg/m\xb3) and (b) (ER\u2081\u2080 = 0.41%, "
        "C\u2080 = 15 \u03bcg/m\xb3) denote the primary long-term and short-term reference scenarios adopted in the main "
        "analysis; the \u226525-year and all-age populations specify the target baseline mortality pools applied in "
        "our burden calculations rather than identical source-cohort age ranges across all cited studies; and "
        "vertical error bars in (a, b) denote deterministic ranges propagated from the lower and upper "
        "endpoints of the published epidemiological effect-size intervals while holding modeled PM\u2082.\u2085 "
        "concentrations fixed (rather than joint statistical confidence intervals combining exposure and "
        "epidemiological uncertainties). (c) Monthly side-by-side short-term attributable non-accidental deaths "
        "under pathways H (light blue bars) and D (pink bars) from January to December 2025 (ER\u2081\u2080 = 0.41% per "
        "10 \u03bcg/m\xb3, C\u2080 = 15 \u03bcg/m\xb3). (d) Left: relative bias of modeled attributable fraction (AF) against "
        "observation-derived AF ((AF_modeled \u2212 AF_observed)/AF_observed \xd7 100%) under pathways H (light blue "
        "bars) and D (pink bars) at held-out test stations for long-term exposure (C\u2080 = 5 \u03bcg/m\xb3, HR\u2081\u2080 = 1.11 "
        "per 10 \u03bcg/m\xb3; n = 40 held-out test stations with \u2265300 valid observation days in 2025) and short-term "
        "lag 0\u20131 exposure (C\u2080 = 15 and 75 \u03bcg/m\xb3, ER\u2081\u2080 = 0.41% per 10 \u03bcg/m\xb3; 44 held-out test stations "
        "comprising 14,808 valid station-days, including 14,759 consecutive two-day windows plus 44 "
        "series-start days and 5 post-gap single days evaluated with same-day concentrations), with error bars "
        "showing 95% percentile bootstrap confidence intervals from B = 1,000 station-cluster resamples holding "
        "HR\u2081\u2080 and ER\u2081\u2080 fixed. Relative biases were calculated from equally weighted station-level mean AFs for "
        "long-term exposure and from summed AFs across all valid station-days for short-term exposure. Right: "
        "percentage contributions (\xd7 100%) of observed daily PM\u2082.\u2085 concentration regimes (<35, 35 to <75, and "
        "\u226575 \u03bcg/m\xb3, with <75 \u03bcg/m\xb3 combined at C\u2080 = 75 \u03bcg/m\xb3) to the cumulative all-station-day short-term AF "
        "difference (\u2211AF_H \u2212 \u2211AF_D), where regime binning follows observed same-day station PM\u2082.\u2085 and pathway "
        "AF follows each pathway's lag 0\u20131 concentration under identical fallback rules."
    ),
    "Fig_S1": (
        "Methodological spatial-structure comparison of 1-km downscaled 2-m air temperature across the "
        "nine-province study domain for a representative winter snapshot (15 January 2025, 02:00 UTC [10:00 "
        "UTC+8]; NetCDF hour index = 338) over the common valid mask (518,600 valid 1-km grid cells without "
        "nearest-neighbor extrapolation; unmodeled coastal, island, and domain-margin areas within the "
        "nine-province boundary are shaded in gray): (a) three-step topography-aware downscaling (3-Step; "
        "range: \u22123.88 to 11.86 \xb0C), (b) regression kriging (RK; range: \u22123.20 to 12.04 \xb0C), and (c) spatial "
        "difference (3-Step \u2212 RK; range: \u22128.44 to +4.76 \xb0C). The difference color scale saturates at \xb13 \xb0C. The "
        "RK field was reconstructed by sampling the same 3-Step temperature field at 25-cell intervals along "
        "both grid axes, retaining 815 valid samples, fitting a linear regression of temperature against "
        "digital elevation model (DEM) elevation, and interpolating the residuals using ordinary kriging. This "
        "comparison assesses spatial structural representation and does not constitute validation against "
        "independent meteorological observations."
    ),
    "Fig_S2": (
        "Spatial distributions of 1-km grid-cell area fractions (0\u20131) for the nine land-cover classes aggregated from the 1-m SinoLC-1 "
        "dataset across the nine-province land mask (564,009 valid 1-km land grid cells, pixel-aligned with the locked PM\u2082.\u2085 modeling domain; "
        "class fractions sum to unity at every valid land cell): (a) cropland, (b) forest, (c) building, (d) inland water, (e) traffic, "
        "(f) barren land, (g) grassland, (h) shrubland, and (i) wetland."
    ),
    "Fig_S3": (
        "Hourly out-of-sample PM\u2082.\u2085 validation density scatter plots comparing (a) Random Forest (RF) and (b) CatBoost predictions against "
        "ground observations across the canonical 44 held-out test stations in 2025 (N = 338,132 station-hours; UTC+8). Axes are displayed over "
        "0\u2013300 \u03bcg/m\u00b3, with 46 (RF) and 75 (CatBoost, comprising 33 negative predictions and 42 pairs above 300 \u03bcg/m\u00b3) station-hour pairs "
        "falling outside the plotting window; all evaluation metrics (R\u00b2, RMSE, and MAE) and ordinary least-squares regression lines (solid red; "
        "dashed black: 1:1 reference) are computed using all 338,132 unmodified pairs without removing negative predictions or high-concentration values."
    ),
    "Fig_S4": (
        "Monthly mean 1-km PM\u2082.\u2085 spatial fields (January\u2013December 2025, UTC+8) generated by applying daily inverse-distance-weighted "
        "residual assimilation (RF\u2013IDW; k = 15, p = 2) from the 254 training/validation stations to the hourly-aggregated (H) daily PM\u2082.\u2085 cube, "
        "overlaid with observed monthly means at active stations among the 44 held-out test sites. Panel headers report pooled out-of-sample "
        "daily evaluation metrics (R\u00b2, RMSE in \u03bcg/m\u00b3, normalized mean bias [NMB], and pooled valid station-days n; 12-month total = 14,808 "
        "station-days, reducing annual pooled RMSE on the same 1-km H grid from 9.22 to 7.36 \u03bcg/m\u00b3, or 20.18%, without filtering stations "
        "by R\u00b2 or minimum monthly valid days)."
    ),
    "Fig_S5": (
        "Spatial distributions of demographic and baseline mortality inputs for the 2025 health burden assessment across the nine-province "
        "domain: (a) mass-conserved 1-km WorldPop population density (total conserved population = 333.45 million across 504,169 populated "
        "grid cells) and (b) county-level annual all-age non-accidental baseline deaths (total = 2,426,216 deaths). Among the 508 county-level "
        "administrative units in the regional GIS dataset, 501 units contain valid 1-km grid cells and positive population and are included in "
        "the estimation, whereas the remaining 7 peripheral boundary units lack valid grid cells and positive population and are excluded. "
        "All-age (2,426,216 deaths) and adult (\u226525 years; 2,404,569 deaths) non-accidental baseline mortality pools are derived by applying "
        "uniform national IHME GBD 2023 (year 2021 for China) cause- and age-specific conversion ratios (q_NE,all = 0.944361 and "
        "q_NE,25+ = 0.935935) to total all-cause baseline deaths and do not imply county-specific age-structure differentiation."
    ),
    "Fig_S6": (
        "County-level PM\u2082.\u2085-attributable non-accidental mortality rates and exposure-pathway signed rate differences (H \u2212 D) across the "
        "501 valid county-level units in 2025 (among 508 regional GIS administrative units, with the remaining 7 units lacking valid grid "
        "coverage and positive population excluded from estimation): (a) long-term attributable mortality rate under pathway H (Suite 1: "
        "HR\u2081\u2080 = 1.11 per 10 \u03bcg/m\u00b3, C\u2080 = 5 \u03bcg/m\u00b3; adult \u226525-year non-accidental baseline mortality pool), (b) long-term signed "
        "rate difference (H \u2212 D, zero-centered diverging scale), (c) short-term daily lag 0\u20131 attributable mortality rate under pathway H "
        "(Suite 3: ER\u2081\u2080 = 0.41% per 10 \u03bcg/m\u00b3, C\u2080 = 15 \u03bcg/m\u00b3; all-age non-accidental baseline mortality pool), and (d) short-term "
        "signed rate difference (H \u2212 D). Both attributable mortality rates and signed rate differences in all four panels are normalized by "
        "each county's total population and expressed as deaths per 100,000 population."
    ),
}


def main():
    t0 = time.time()
    assert not os.path.exists(os.path.join(OUT_ROOT, "EP_Sealed_Appendix_Figures_600dpi"))
    os.makedirs(APP_V2_DIR, exist_ok=True)

    main_sha_before = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=MAIN_SEALED_DIR, capture_output=True, text=True, check=True)
    v1_sha_before = subprocess.run(["sha256sum", "-c", "SHA256SUMS_CANDIDATE"], cwd=APP_V1_DIR, capture_output=True, text=True, check=True)

    locked_repo_inputs = {
        "EP_Round4_Outputs/EP_Appendix_S1_S2_S3_Native.npz": os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Appendix_S1_S2_S3_Native.npz"),
        "EP_Round4_Outputs/EP_Round4_Clipped_GIS.json": os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Round4_Clipped_GIS.json"),
        "EP_BaseFix_Outputs/EP_LandCover_9Prov_851x851.npz": os.path.join(OUT_ROOT, "EP_LandCover_9Prov_851x851.npz"),
        "EP_BaseFix_Outputs/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz": os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"),
        "EP_BaseFix_Outputs/EP_BaseFix_Verification_Report.json": os.path.join(OUT_ROOT, "EP_BaseFix_Verification_Report.json"),
        "EP_BaseFix_Outputs/EP_GBD2023_4Suite_Final_Report.json": os.path.join(OUT_ROOT, "EP_GBD2023_4Suite_Final_Report.json"),
        "EP_BaseFix_Outputs/EP_GBD2023_508Counties_4Suite_Summary.csv": os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"),
        "EP_BaseFix_Outputs/EP_GBD2023_Provincial_4Suite_Summary.csv": os.path.join(OUT_ROOT, "EP_GBD2023_Provincial_4Suite_Summary.csv"),
        "EP_Fig1_Fig4_Stats/EP_44Stations_Daily_Scatter_14808.csv": os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv"),
        "❀61_重绘附录FigS1至S6候选版与三级碰撞质检_600dpi.py": os.path.join(REPO_DIR, "❀61_重绘附录FigS1至S6候选版与三级碰撞质检_600dpi.py"),
    }
    sha_repo_before = {k: sha256_of(p) for k, p in locked_repo_inputs.items()}
    assert all(v is not None for v in sha_repo_before.values())

    upstream_inputs = {
        "PM25_Daily_H_2025_365x724201_float32.npy": CUBE_H_PATH,
        "dates_2025_UTC8_9Prov.json": DATES_JSON_PATH,
        "YRD_PM25_Hourly_ML_Dataset_2025.parquet": HOURLY_PARQUET_PATH,
    }
    print("[Pre-check] Hashing locked repo & upstream (H cube / dates JSON / hourly Parquet) inputs...", flush=True)
    sha_upstream_before = {k: sha256_of(p) for k, p in upstream_inputs.items() if os.path.exists(p)}

    land_path, prov_paths, city_paths, county_paths, county_geoms, _ = load_gis(REPO_DIR)
    figures_report, stats_report = {}, {}

    print("[1/6] Building & auditing FigS1 v2 (native common valid mask, zero nearest-neighbor fill)...", flush=True)
    figures_report["FigS1"], stats_report["FigS1"] = build_fig_s1(land_path, prov_paths, city_paths)
    print("[2/6] Copying & SHA-256 verifying approved FigS2 (raw byte copy from Round 1)...", flush=True)
    figures_report["FigS2"], stats_report["FigS2"] = copy_and_verify_approved_fig_s2()
    print("[3/6] Building & auditing FigS3 v2 (independent non-occluding stats box, full 338,132 pairs)...", flush=True)
    figures_report["FigS3"], stats_report["FigS3"] = build_fig_s3()
    print("[4/6] Building & auditing FigS4 v2 (44-station x 12-month border clipping fix incl. 2368A)...", flush=True)
    figures_report["FigS4"], stats_report["FigS4"] = build_fig_s4(land_path, prov_paths, city_paths)
    print("[5/6] Building & auditing FigS5 v2 (508-unit visibility audit & legend cleanup)...", flush=True)
    figures_report["FigS5"], stats_report["FigS5"] = build_fig_s5(land_path, prov_paths, county_paths, county_geoms)
    print("[6/6] Building & auditing FigS6 v2 (signed rate difference H-D & legend cleanup)...", flush=True)
    figures_report["FigS6"], stats_report["FigS6"] = build_fig_s6(prov_paths, county_paths, county_geoms)

    assert subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=MAIN_SEALED_DIR, capture_output=True, text=True, check=True).stdout == main_sha_before.stdout
    assert subprocess.run(["sha256sum", "-c", "SHA256SUMS_CANDIDATE"], cwd=APP_V1_DIR, capture_output=True, text=True, check=True).stdout == v1_sha_before.stdout
    sha_repo_after = {k: sha256_of(p) for k, p in locked_repo_inputs.items()}
    sha_upstream_after = {k: sha256_of(p) for k, p in upstream_inputs.items() if os.path.exists(p)}
    assert sha_repo_before == sha_repo_after and sha_upstream_before == sha_upstream_after

    cand_sha_lines = [f"{sha256_of(os.path.join(APP_V2_DIR, fn))}  {fn}" for fn in [f"FigS{i}.{ext}" for i in range(1, 7) for ext in ("png", "pdf")]]
    with open(os.path.join(APP_V2_DIR, "SHA256SUMS_CANDIDATE_V2"), "w", encoding="utf-8") as f:
        f.write("\n".join(cand_sha_lines) + "\n")
    subprocess.run(["sha256sum", "-c", "SHA256SUMS_CANDIDATE_V2"], cwd=APP_V2_DIR, check=True)

    out_report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "environment": {"python": sys.executable, "matplotlib": matplotlib.__version__, "mathtext_shrink_factor": _mt.SHRINK_FACTOR},
        "candidate_v2_directory": "EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi_v2/",
        "round1_candidate_preserved_unchanged": True,
        "sealed_appendix_directory_created": os.path.exists(os.path.join(OUT_ROOT, "EP_Sealed_Appendix_Figures_600dpi")),
        "main_sealed_15_sha256sums_ok": True,
        "locked_repo_9_inputs_sha256_unchanged": True,
        "locked_repo_9_inputs_sha256": sha_repo_after,
        "upstream_3_inputs_sha256_unchanged": True,
        "upstream_3_inputs_sha256": sha_upstream_after,
        "figures_candidate_v2_audit": figures_report,
        "scientific_and_specialized_qc_audit": stats_report,
        "revised_english_captions": REVISED_ENGLISH_CAPTIONS,
    }
    report_p = os.path.join(APP_V2_DIR, "EP_Appendix_S1_to_S6_Candidate_v2_Audit_Report.json")
    with open(report_p, "w", encoding="utf-8") as f:
        json.dump(out_report, f, ensure_ascii=False, indent=2)

    print("=" * 96)
    print(f"候选版 v2 完成 ({out_report['elapsed_seconds']} s) | 主图15项 OK ✅ | 第一轮12项 OK ✅ | 仓库9项+上游3项锁库一致 ✅")
    for k in [f"FigS{i}" for i in range(1, 7)]:
        fa = figures_report[k]
        print(f"  [{k}] {fa['geometry_audit']['canvas_px']} | min_pt={fa['pdf_font_audit']['min_pdf_pt_at_17cm']} | PNG={fa['png_sha256'][:16]}... | PDF={fa['pdf_sha256'][:16]}...")
    print("=" * 96)


if __name__ == "__main__":
    main()
