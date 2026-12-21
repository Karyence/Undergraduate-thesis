#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀53_封板Fig5并重绘Fig6_年均PM25空间三联图_600dpi.py
1. 将已通过实验室独立复核的 Fig5_v2.png / Fig5_v2.pdf 正式封板归入 EP_BaseFix_Outputs/EP_Sealed_Final_Figures_600dpi/Fig5.png (.pdf)，
   并将 ❀51 中第 143/175/194/201 行全部统一为原始精度求差后独立落盘为 ❀51b_重绘Fig5_统一原始精度求差_600dpi.py（不覆盖 ❀51）。
2. 基于锁定底座 (EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz + 标准 44 站 EP_44Stations_Daily_Scatter_14808.csv + 9省裁剪GIS边界)
   绘制正文 Fig. 6（600 DPI PNG + 白底矢量 PDF：Fig6_v2.png / Fig6_v2.pdf），保留全部历史原图不覆盖。
"""
import json, os, shutil
import numpy as np
import pandas as pd
from shapely import wkb
from shapely.ops import unary_union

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

REPO_DIR = "/home/wangzonghan/1" if os.path.exists("/home/wangzonghan/1") else os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
FIG_DIR = os.path.join(OUT_ROOT, "EP_Figures_600dpi")
SEAL_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")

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


def reshape_grid(lons, lats, vals):
    ix = np.clip(np.rint((lons - 114.5) * 100.0).astype(int), 0, 850)
    iy = np.clip(np.rint((lats - 27.0) * 100.0).astype(int), 0, 850)
    grid = np.full((851, 851), np.nan, dtype=np.float64)
    grid[iy, ix] = vals
    return grid


def setup_enlarged_map_ax(ax, show_left=True):
    ax.set_xlim(114.5, 123.0)
    ax.set_ylim(27.0, 35.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")
    xticks = [115.0, 117.0, 119.0, 121.0]
    yticks = [28.0, 30.0, 32.0, 34.0]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{int(x)}\u00b0E" for x in xticks], fontsize=11.4, color="#111111")
    ax.set_yticklabels([f"{int(y)}\u00b0N" for y in yticks] if show_left else [], fontsize=11.4, color="#111111")
    ax.grid(True, linestyle="--", linewidth=0.40, color="#888888", alpha=0.45, zorder=1)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#222222")
        sp.set_linewidth(0.95)
    ax.tick_params(axis="both", which="major", length=3.8, width=0.90, colors="#111111", pad=3.0)


def add_admin_overlays(ax, prov_paths, city_paths, prov_lw=0.82, city_lw=0.38):
    if city_paths:
        ax.add_collection(PatchCollection(
            [PathPatch(p) for p in city_paths],
            facecolor="none", edgecolor="#555555", linewidths=city_lw, linestyles="--", alpha=0.72, zorder=4
        ))
    ax.add_collection(PatchCollection(
        [PathPatch(p) for p in prov_paths],
        facecolor="none", edgecolor="#1E1E1E", linewidths=prov_lw, linestyles="-", alpha=1.0, zorder=5
    ))


def archive_fig5_and_unified_script():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(SEAL_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        src_f5 = os.path.join(FIG_DIR, f"Fig5_v2.{ext}")
        if os.path.exists(src_f5):
            shutil.copy2(src_f5, os.path.join(SEAL_DIR, f"Fig5.{ext}"))
            print(f"📌 已正式封板归档: EP_Sealed_Final_Figures_600dpi/Fig5.{ext}")

    p51 = os.path.join(REPO_DIR, "❀51_重绘Fig5_站点分层验证与区域暴露_600dpi.py")
    p51b = os.path.join(REPO_DIR, "❀51b_重绘Fig5_统一原始精度求差_600dpi.py")
    if os.path.exists(p51):
        s = open(p51, "r", encoding="utf-8").read()
        s = (
            s.replace("diff_c = [round(h_v, 1) - round(d_v, 1) for h_v, d_v in zip(val_ch, val_cd)]",
                      "diff_c = [h_v - d_v for h_v, d_v in zip(val_ch, val_cd)]")
             .replace("fmt_signed(dh_r - dd_r, 2)", "fmt_signed(rmse_diff[i], 2)")
             .replace("fmt_signed(mh_r - md_r, 2)", "fmt_signed(me_diff[i], 2)")
        )
        compile(s, p51b, "exec")
        open(p51b, "w", encoding="utf-8").write(s)
        print("📌 已独立落盘统一原始精度求差备份脚本: ❀51b_重绘Fig5_统一原始精度求差_600dpi.py")


def main():
    archive_fig5_and_unified_script()

    npz = np.load(os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"), allow_pickle=True)
    lons = npz["lon"].astype(np.float64)
    lats = npz["lat"].astype(np.float64)
    mh = reshape_grid(lons, lats, npz["mean_h"].astype(np.float64))
    md = reshape_grid(lons, lats, npz["mean_d"].astype(np.float64))
    mdiff = mh - md

    with open(os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Round4_Clipped_GIS.json"), "r", encoding="utf-8") as f:
        gis = json.load(f)
    prov_geoms = [wkb.loads(bytes.fromhex(it["w"])) for it in gis["中国_省.shp"]]
    city_geoms = [wkb.loads(bytes.fromhex(it["w"])) for it in gis["中国_市.shp"]]
    land_path = shapely_to_mpl_path(unary_union(prov_geoms))
    prov_paths = [p for p in (shapely_to_mpl_path(g) for g in prov_geoms) if p is not None]
    city_paths = [p for p in (shapely_to_mpl_path(g) for g in city_geoms) if p is not None]

    sc = pd.read_csv(os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv"))
    st = sc.groupby(["site_code", "lon", "lat"], as_index=False).agg(
        n_days=("obs_daily", "count"),
        obs_mean=("obs_daily", "mean"),
    )
    assert len(st) == 44, f"Expected 44 canonical test stations, got {len(st)}"
    st_full = st[st["n_days"] >= 324].copy()
    st_part = st[st["n_days"] < 324].copy()
    print(f"📍 唯一标准 44 站叠加校验: 全年有效站 n={len(st_full)}, 非完整年站 n={len(st_part)}")

    base_spec = plt.get_cmap("Spectral_r")
    cmap_conc = LinearSegmentedColormap.from_list("EP_Spectral_Soft", base_spec(np.linspace(0.08, 0.89, 256)))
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

    fig = plt.figure(figsize=(11.5, 5.55), dpi=600)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 3, left=0.072, right=0.976, top=0.950, bottom=0.332, wspace=0.062)

    extent = [114.495, 123.005, 26.995, 35.505]
    norm_conc = Normalize(vmin=20.0, vmax=48.0)
    norm_diff = TwoSlopeNorm(vmin=-5.0, vcenter=0.0, vmax=5.0)

    panels = [
        ("(a)", mh, cmap_conc, norm_conc, True, 0.94, "bilinear"),
        ("(b)", md, cmap_conc, norm_conc, True, 0.94, "bilinear"),
        ("(c)", mdiff, cmap_diff_ipcc, norm_diff, False, 0.96, "nearest"),
    ]

    axes = []
    for idx, (plabel, arr, cmap_obj, norm, overlay_sites, alp, interp_mode) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        setup_enlarged_map_ax(ax, show_left=(idx == 0))
        im = ax.imshow(
            arr, origin="lower", extent=extent, cmap=cmap_obj, norm=norm,
            interpolation=interp_mode, alpha=alp, zorder=2
        )
        im.set_clip_path(PathPatch(land_path, transform=ax.transData))
        add_admin_overlays(ax, prov_paths, city_paths, prov_lw=0.82, city_lw=0.38)

        if overlay_sites:
            ax.scatter(
                st_full["lon"].values, st_full["lat"].values,
                c=st_full["obs_mean"].values, cmap=cmap_obj, norm=norm,
                s=44, marker="o", edgecolors="#1F1F1F", linewidths=0.88, zorder=6
            )
            ax.scatter(
                st_part["lon"].values, st_part["lat"].values,
                c="#D5D8DC", s=38, marker="X", edgecolors="#4A4A4A", linewidths=0.72, zorder=6
            )
        axes.append(ax)

    for idx, plabel in enumerate(["(a)", "(b)", "(c)"]):
        pos = axes[idx].get_position()
        cx = 0.5 * (pos.x0 + pos.x1)
        fig.text(cx, 0.264, plabel, fontsize=14.5, fontweight="bold", ha="center", va="top", color="#111111")

    x0_ab = axes[0].get_position().x0 + 0.024
    x1_ab = axes[1].get_position().x1 - 0.024
    cax1 = fig.add_axes([x0_ab, 0.170, x1_ab - x0_ab, 0.026])
    cb1 = fig.colorbar(ScalarMappable(norm=norm_conc, cmap=cmap_conc), cax=cax1, orientation="horizontal", extend="both")
    cb1.set_ticks([20, 24, 28, 32, 36, 40, 44, 48])
    cb1.ax.tick_params(labelsize=11.3, length=3.6, width=0.88)
    cb1.outline.set_linewidth(0.88)
    cb1.set_label(r"Annual-mean $\mathrm{PM_{2.5}}$ concentration" + " (\u03bcg/m\u00b3)", fontsize=12.4, labelpad=4.0, color="#111111")

    x0_c = axes[2].get_position().x0 + 0.005
    x1_c = axes[2].get_position().x1 - 0.005
    cax2 = fig.add_axes([x0_c, 0.170, x1_c - x0_c, 0.026])
    cb2 = fig.colorbar(ScalarMappable(norm=norm_diff, cmap=cmap_diff_ipcc), cax=cax2, orientation="horizontal", extend="both")
    cb2.set_ticks([-5.0, -2.5, 0.0, 2.5, 5.0])
    cb2.set_ticklabels(["\u22125", "\u22122.5", "0", "+2.5", "+5"])
    cb2.ax.tick_params(labelsize=11.2, length=3.6, width=0.88)
    cb2.outline.set_linewidth(0.88)
    cb2.set_label("Pathway difference, H \u2212 D (\u03bcg/m\u00b3)", fontsize=12.4, labelpad=4.0, color="#111111")

    h_valid = mlines.Line2D([], [], color="none", marker="o", markerfacecolor="white", markeredgecolor="#1F1F1F", markeredgewidth=1.05, markersize=8.0, label=f"Full-year test stations (n = {len(st_full)})")
    h_part = mlines.Line2D([], [], color="none", marker="X", markerfacecolor="#D5D8DC", markeredgecolor="#4A4A4A", markeredgewidth=0.82, markersize=8.0, label=f"Incomplete-year test stations (n = {len(st_part)})")
    h_prov = mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.7, label="Provincial boundary")
    h_city = mlines.Line2D([], [], color="#555555", linestyle="--", linewidth=1.25, label="City boundary")

    fig.legend(
        handles=[h_valid, h_part, h_prov, h_city],
        loc="lower center", bbox_to_anchor=(0.50, 0.003), ncol=4,
        frameon=False, fontsize=11.7, columnspacing=1.45, handletextpad=0.50
    )

    out_png = os.path.join(FIG_DIR, "Fig6_v2.png")
    out_pdf = os.path.join(FIG_DIR, "Fig6_v2.pdf")
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.07, facecolor="white")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.07, facecolor="white")
    plt.close(fig)
    print(f"✅ Fig6_v2 渲染完成: PNG={os.path.getsize(out_png):,} B | PDF={os.path.getsize(out_pdf):,} B")


if __name__ == "__main__":
    main()
