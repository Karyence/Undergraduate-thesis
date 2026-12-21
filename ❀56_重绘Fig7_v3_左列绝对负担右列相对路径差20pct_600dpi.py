#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀56_重绘Fig7_v3_左列绝对负担右列相对路径差20pct_600dpi.py
按最终拍板的【方案 2】绘制正文 Fig. 7 终版 (Fig7_v3.png / Fig7_v3.pdf, 600 DPI)：
- (a) 长期主分析 (Suite 1, China-PAR HR10=1.11, C0=5 μg/m³) 路径 H 绝对归因死亡人数 [0, 3,500] (extend="max")
- (b) 长期主分析 相对路径差 (H − D)/D (%) [−20, +20] (TwoSlopeNorm(vcenter=0), extend="both")
- (c) 短期主分析 (Suite 3, Liu et al. 2019 ER10=0.41%, C0=15 μg/m³) 路径 H 绝对归因死亡人数 [0, 120] (extend="max")
- (d) 短期主分析 相对路径差 (H − D)/D (%) [−20, +20] (TwoSlopeNorm(vcenter=0), extend="both")
7 个无人口边缘多边形 (pop <= 0) 严格设为 NaN (No data)，严禁将 0/0 填为 0%。保留历史原图不覆盖。
"""
import json, os
import numpy as np
import pandas as pd
from shapely import wkb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
from matplotlib.colors import Normalize, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.collections import PatchCollection

REPO_DIR = "/home/wangzonghan/1"
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
FIG_DIR = os.path.join(OUT_ROOT, "EP_Figures_600dpi")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


def ring_to_codes_verts(coords):
    arr = np.asarray(coords, dtype=np.float64)[:, :2]
    n = len(arr)
    if n == 0:
        return [], np.empty((0, 2))
    codes = [Path.MOVETO] + [Path.LINETO] * (n - 2) + [Path.CLOSEPOLY] if n >= 3 else [Path.MOVETO] + [Path.LINETO] * (n - 1)
    return codes, arr


def shapely_to_mpl_path(geom):
    if geom is None or geom.is_empty:
        return None
    all_codes, all_verts = [], []

    def add_poly(poly):
        c, v = ring_to_codes_verts(poly.exterior.coords)
        if c:
            all_codes.extend(c); all_verts.append(v)
        for interior in poly.interiors:
            ci, vi = ring_to_codes_verts(interior.coords)
            if ci:
                all_codes.extend(ci); all_verts.append(vi)

    gt = geom.geom_type
    if gt == "Polygon":
        add_poly(geom)
    elif gt in ("MultiPolygon", "GeometryCollection"):
        for sub in geom.geoms:
            if sub.geom_type == "Polygon":
                add_poly(sub)
            elif sub.geom_type == "MultiPolygon":
                for p in sub.geoms:
                    add_poly(p)
    return Path(np.vstack(all_verts), all_codes) if all_codes else None


def setup_calibrated_map_ax(ax, S, show_left=True):
    ax.set_xlim(114.5, 123.0)
    ax.set_ylim(27.0, 35.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")
    xticks = [115.0, 117.0, 119.0, 121.0]
    yticks = [28.0, 30.0, 32.0, 34.0]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{int(x)}\u00b0E" for x in xticks], fontsize=11.4 * S, color="#111111")
    ax.set_yticklabels([f"{int(y)}\u00b0N" for y in yticks] if show_left else [], fontsize=11.4 * S, color="#111111")
    ax.grid(True, linestyle="--", linewidth=0.40 * S, color="#888888", alpha=0.45, zorder=1)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#222222")
        sp.set_linewidth(0.95 * S)
    ax.tick_params(axis="both", which="major", length=3.8 * S, width=0.90 * S, colors="#111111", pad=3.0 * S)


def draw_county_map(ax, paths_list, values, cmap_obj, norm, prov_paths, S, nodata_rgba=(0.90, 0.90, 0.90, 1.0)):
    patches, colors = [], []
    for p, val in zip(paths_list, values):
        if p is not None:
            patches.append(PathPatch(p))
            colors.append(cmap_obj(norm(val)) if np.isfinite(val) else nodata_rgba)
    pc = PatchCollection(patches, facecolors=colors, edgecolors="#686868", linewidths=0.25 * S, zorder=3)
    ax.add_collection(pc)
    pc_prov = PatchCollection(
        [PathPatch(p) for p in prov_paths],
        facecolor="none", edgecolor="#1E1E1E", linewidths=0.82 * S, zorder=5
    )
    ax.add_collection(pc_prov)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Round4_Clipped_GIS.json"), "r", encoding="utf-8") as f:
        gis = json.load(f)
    prov_paths = [p for p in (shapely_to_mpl_path(wkb.loads(bytes.fromhex(it["w"]))) for it in gis["中国_省.shp"]) if p is not None]
    county_paths = [shapely_to_mpl_path(wkb.loads(bytes.fromhex(it["w"]))) for it in gis["中国_县.shp"]]

    cdf = pd.read_csv(os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"))
    assert len(cdf) == len(county_paths) == 508
    pop_mask = (cdf["pop"].values > 0.0) & (cdf["n_pix"].values > 0)
    assert int(pop_mask.sum()) == 501 and int((~pop_mask).sum()) == 7

    lt_h_raw = cdf["lt_s1_h"].values.astype(np.float64)
    lt_d_raw = cdf["lt_s1_d"].values.astype(np.float64)
    st_h_raw = cdf["st_s3_h"].values.astype(np.float64)
    st_d_raw = cdf["st_s3_d"].values.astype(np.float64)

    lt_h_plot = np.full(508, np.nan, dtype=np.float64)
    st_h_plot = np.full(508, np.nan, dtype=np.float64)
    lt_rel_pct = np.full(508, np.nan, dtype=np.float64)
    st_rel_pct = np.full(508, np.nan, dtype=np.float64)

    valid_lt = pop_mask & (lt_d_raw > 0.0)
    valid_st = pop_mask & (st_d_raw > 0.0)
    assert int(valid_lt.sum()) == 501 and int(valid_st.sum()) == 501

    lt_h_plot[pop_mask] = lt_h_raw[pop_mask]
    st_h_plot[pop_mask] = st_h_raw[pop_mask]
    lt_rel_pct[valid_lt] = (lt_h_raw[valid_lt] - lt_d_raw[valid_lt]) / lt_d_raw[valid_lt] * 100.0
    st_rel_pct[valid_st] = (st_h_raw[valid_st] - st_d_raw[valid_st]) / st_d_raw[valid_st] * 100.0

    assert np.isnan(lt_rel_pct[~pop_mask]).all() and np.isnan(st_rel_pct[~pop_mask]).all()
    assert np.isfinite(lt_rel_pct[pop_mask]).all() and np.isfinite(st_rel_pct[pop_mask]).all()

    print("Fig7_v3 方案2 数据核验通过 (501 有人口区县有效，7 空多边形严格为 NaN):")
    print(f"  LT Suite 1: sum_H={lt_h_raw[pop_mask].sum():,.2f}, domain_rel={(lt_h_raw[pop_mask].sum()-lt_d_raw[pop_mask].sum())/lt_d_raw[pop_mask].sum()*100:+.2f}%, "
          f"county_median={np.median(lt_rel_pct[pop_mask]):+.2f}%, P90={np.percentile(lt_rel_pct[pop_mask],90):+.2f}%, |rel|>20%: {int((np.abs(lt_rel_pct[pop_mask])>20).sum())}")
    print(f"  ST Suite 3: sum_H={st_h_raw[pop_mask].sum():,.2f}, domain_rel={(st_h_raw[pop_mask].sum()-st_d_raw[pop_mask].sum())/st_d_raw[pop_mask].sum()*100:+.2f}%, "
          f"county_median={np.median(st_rel_pct[pop_mask]):+.2f}%, P90={np.percentile(st_rel_pct[pop_mask],90):+.2f}%, |rel|>20%: {int((np.abs(st_rel_pct[pop_mask])>20).sum())}")

    W_FIG, H_FIG = 10.0, 11.45
    S = W_FIG / 11.5

    cmap_seq_warm = LinearSegmentedColormap.from_list(
        "EP_IPCC_WarmSeq",
        [
            (0.00, "#FFFDF7"),
            (0.14, "#FFF4C2"),
            (0.35, "#FDD178"),
            (0.60, "#F38D4B"),
            (0.82, "#D84737"),
            (1.00, "#9A1C2B"),
        ],
        N=512,
    )
    cmap_diff_ipcc = LinearSegmentedColormap.from_list(
        "EP_IPCC_BlueWhiteOrangeRed",
        [
            (0.00, "#164A84"),
            (0.18, "#2F79B9"),
            (0.34, "#68B3E2"),
            (0.45, "#BAE3F7"),
            (0.50, "#FFFFFF"),
            (0.57, "#FFF6C4"),
            (0.68, "#FDD07A"),
            (0.80, "#F38D4B"),
            (0.91, "#D84737"),
            (1.00, "#9A1C2B"),
        ],
        N=512,
    )

    fig = plt.figure(figsize=(W_FIG, H_FIG), dpi=600)
    fig.patch.set_facecolor("white")

    gs_top = gridspec.GridSpec(1, 2, left=0.076, right=0.968, top=0.978, bottom=0.630, wspace=0.076)
    gs_bot = gridspec.GridSpec(1, 2, left=0.076, right=0.968, top=0.506, bottom=0.158, wspace=0.076)

    norm_lt_h = Normalize(vmin=0.0, vmax=3500.0)
    norm_st_h = Normalize(vmin=0.0, vmax=120.0)
    norm_rel_20 = TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=20.0)

    ax_a = fig.add_subplot(gs_top[0, 0])
    setup_calibrated_map_ax(ax_a, S, show_left=True)
    draw_county_map(ax_a, county_paths, lt_h_plot, cmap_seq_warm, norm_lt_h, prov_paths, S)

    ax_b = fig.add_subplot(gs_top[0, 1])
    setup_calibrated_map_ax(ax_b, S, show_left=False)
    draw_county_map(ax_b, county_paths, lt_rel_pct, cmap_diff_ipcc, norm_rel_20, prov_paths, S)

    ax_c = fig.add_subplot(gs_bot[0, 0])
    setup_calibrated_map_ax(ax_c, S, show_left=True)
    draw_county_map(ax_c, county_paths, st_h_plot, cmap_seq_warm, norm_st_h, prov_paths, S)

    ax_d = fig.add_subplot(gs_bot[0, 1])
    setup_calibrated_map_ax(ax_d, S, show_left=False)
    draw_county_map(ax_d, county_paths, st_rel_pct, cmap_diff_ipcc, norm_rel_20, prov_paths, S)

    pa, pb = ax_a.get_position(), ax_b.get_position()
    y_lbl_top = pa.y0 - 0.030
    y_cb_top = pa.y0 - 0.070
    fig.text(0.5 * (pa.x0 + pa.x1), y_lbl_top, "(a)", fontsize=14.5 * S, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pb.x0 + pb.x1), y_lbl_top, "(b)", fontsize=14.5 * S, fontweight="bold", ha="center", va="top", color="#111111")

    cax_a = fig.add_axes([pa.x0 + 0.015, y_cb_top, pa.width - 0.030, 0.0130])
    cb_a = fig.colorbar(ScalarMappable(norm=norm_lt_h, cmap=cmap_seq_warm), cax=cax_a, orientation="horizontal", extend="max")
    cb_a.set_ticks([0, 700, 1400, 2100, 2800, 3500])
    cb_a.set_ticklabels(["0", "700", "1,400", "2,100", "2,800", "3,500"])
    cb_a.ax.tick_params(labelsize=11.2 * S, length=3.4 * S, width=0.88 * S)
    cb_a.outline.set_linewidth(0.88 * S)
    cb_a.set_label("Long-term attributable deaths under H (deaths/county)", fontsize=12.2 * S, labelpad=3.8 * S, color="#111111")

    cax_b = fig.add_axes([pb.x0 + 0.015, y_cb_top, pb.width - 0.030, 0.0130])
    cb_b = fig.colorbar(ScalarMappable(norm=norm_rel_20, cmap=cmap_diff_ipcc), cax=cax_b, orientation="horizontal", extend="both")
    cb_b.set_ticks([-20, -10, 0, 10, 20])
    cb_b.set_ticklabels(["\u221220", "\u221210", "0", "+10", "+20"])
    cb_b.ax.tick_params(labelsize=11.2 * S, length=3.4 * S, width=0.88 * S)
    cb_b.outline.set_linewidth(0.88 * S)
    cb_b.set_label("Long-term relative pathway difference, (H \u2212 D)/D (%)", fontsize=12.2 * S, labelpad=3.8 * S, color="#111111")

    pc_pos, pd_pos = ax_c.get_position(), ax_d.get_position()
    y_lbl_bot = pc_pos.y0 - 0.030
    y_cb_bot = pc_pos.y0 - 0.070
    fig.text(0.5 * (pc_pos.x0 + pc_pos.x1), y_lbl_bot, "(c)", fontsize=14.5 * S, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pd_pos.x0 + pd_pos.x1), y_lbl_bot, "(d)", fontsize=14.5 * S, fontweight="bold", ha="center", va="top", color="#111111")

    cax_c = fig.add_axes([pc_pos.x0 + 0.015, y_cb_bot, pc_pos.width - 0.030, 0.0130])
    cb_c = fig.colorbar(ScalarMappable(norm=norm_st_h, cmap=cmap_seq_warm), cax=cax_c, orientation="horizontal", extend="max")
    cb_c.set_ticks([0, 30, 60, 90, 120])
    cb_c.ax.tick_params(labelsize=11.2 * S, length=3.4 * S, width=0.88 * S)
    cb_c.outline.set_linewidth(0.88 * S)
    cb_c.set_label("Short-term attributable deaths under H (deaths/county)", fontsize=12.2 * S, labelpad=3.8 * S, color="#111111")

    cax_d = fig.add_axes([pd_pos.x0 + 0.015, y_cb_bot, pd_pos.width - 0.030, 0.0130])
    cb_d = fig.colorbar(ScalarMappable(norm=norm_rel_20, cmap=cmap_diff_ipcc), cax=cax_d, orientation="horizontal", extend="both")
    cb_d.set_ticks([-20, -10, 0, 10, 20])
    cb_d.set_ticklabels(["\u221220", "\u221210", "0", "+10", "+20"])
    cb_d.ax.tick_params(labelsize=11.2 * S, length=3.4 * S, width=0.88 * S)
    cb_d.outline.set_linewidth(0.88 * S)
    cb_d.set_label("Short-term relative pathway difference, (H \u2212 D)/D (%)", fontsize=12.2 * S, labelpad=3.8 * S, color="#111111")

    h_prov = mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.7 * S, label="Provincial boundary")
    h_cnty = mlines.Line2D([], [], color="#686868", linestyle="-", linewidth=0.95 * S, label="County boundary")
    fig.legend(
        handles=[h_prov, h_cnty],
        loc="lower center", bbox_to_anchor=(0.50, 0.000), ncol=2,
        frameon=False, fontsize=11.7 * S, columnspacing=2.2, handletextpad=0.55
    )

    out_png = os.path.join(FIG_DIR, "Fig7_v3.png")
    out_pdf = os.path.join(FIG_DIR, "Fig7_v3.pdf")
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.07, facecolor="white")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.07, facecolor="white")
    plt.close(fig)
    print(f"Fig7_v3 渲染完成: PNG={os.path.getsize(out_png):,} B | PDF={os.path.getsize(out_pdf):,} B")


if __name__ == "__main__":
    main()
