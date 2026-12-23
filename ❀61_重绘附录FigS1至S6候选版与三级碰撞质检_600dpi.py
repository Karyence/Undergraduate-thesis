#!/home/wangzonghan/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
❀61_重绘附录FigS1至S6候选版与三级碰撞质检_600dpi.py
运行环境说明：
  - Python: /home/wangzonghan/anaconda3/bin/python
  - Matplotlib: 3.10.8（显式设置私有属性 matplotlib._mathtext.SHRINK_FACTOR = 0.80，使 ≥8.0 pt 主字号的上下标在 17 cm 物理画布下实读 ≥6.40 pt ≥ 6.0 pt）
  - 字体栈: Liberation Serif + STIXGeneral (pdf.fonttype=42, ps.fonttype=42，与已封板 Fig. 6/7/8 完全一致)

保护边界与审定规范：
  1. 严格只读锁库 JSON/CSV/NPZ、历史图件/脚本及主图正式封板目录 EP_Sealed_Final_Figures_600dpi/（执行前后校验主图 15 项 SHA256SUMS 及全部锁库文件哈希 100% 不变）。
  2. 禁止重训、禁止重推、禁止重划测试站；严格采用 ❀47 底座 + ❀49 GBD 2023 (year=2021) + 标准 44 独立测试站（❀52 Jan1Fix 仅作敏感性对照，不混入附图）。
  3. 统一在 17.00 cm 物理宽度 (6.6933333 in, 4016 px @ 600 DPI) 下原生绘制候选图 FigS1–FigS6 (.png + 嵌字矢量 .pdf)，输出至候选目录：
     EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi/（暂不写入正式封板目录 EP_Sealed_Appendix_Figures_600dpi/，待独立终审批准后再归档）。
  4. 逐图执行 Agg 600-DPI 几何碰撞检查（文字-文字、文字-坐标脊线/色标框、图例-其他元素、画布四边净距）、PDF 实读 /Tf 字号与 pdffonts 嵌字核验，
     以及 PNG / Poppler (pdftoppm 600 dpi) / MuPDF (mutool draw 600 dpi) 三种实际成品像素级核验。
"""
import calendar, hashlib, itertools, json, math, os, re, shutil, subprocess, sys, tempfile, time, zlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from shapely import wkb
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
from matplotlib.patches import PathPatch
from matplotlib.collections import PatchCollection
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

REPO_DIR = os.environ.get("EP_REPO_DIR_OVERRIDE", "/home/wangzonghan/1")
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
APP_CAND_DIR = os.path.join(OUT_ROOT, "EP_Appendix_Figures_600dpi")
MAIN_SEALED_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")

CUBE_H_PATH = os.environ.get(
    "EP_CUBE_H_OVERRIDE",
    "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube/PM25_Daily_H_2025_365x724201_float32.npy",
)
DATES_JSON_PATH = os.environ.get(
    "EP_DATES_JSON_OVERRIDE",
    "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube/dates_2025_UTC8_9Prov.json",
)
HOURLY_PARQUET_PATH = os.environ.get(
    "EP_PARQUET_OVERRIDE",
    "/home/wangzonghan/bisheshuju/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet",
)
FALLBACK_S4_GRID_NPZ = os.environ.get("EP_FALLBACK_S4_NPZ", "")

W_CM = 17.0
W_IN = 4016.0 / 600.0  # 6.6933333 in -> exact 4016 px (17.00 cm) @ 600 DPI
DPI = 600
NODATA_RGBA = (0.90, 0.90, 0.90, 1.0)  # #E6E6E6 matching sealed Fig. 7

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
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_minus(val, decimals=2, plus=False):
    if abs(val) < 0.5 * (10 ** (-decimals)):
        return f"{0.0:.{decimals}f}"
    sign = "\u2212" if val < 0 else ("+" if plus else "")
    return f"{sign}{abs(val):.{decimals}f}"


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
            all_codes.extend(c)
            all_verts.append(v)
        for interior in poly.interiors:
            ci, vi = ring_to_codes_verts(interior.coords)
            if ci:
                all_codes.extend(ci)
                all_verts.append(vi)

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


def fill_coastal_fringe(arr):
    mask = np.isnan(arr)
    if not mask.any():
        return arr
    idx = distance_transform_edt(mask, return_distances=False, return_indices=True)
    return arr[tuple(idx)]


def load_gis(repo_dir):
    gis_p = os.path.join(repo_dir, "EP_Round4_Outputs", "EP_Round4_Clipped_GIS.json")
    with open(gis_p, "r", encoding="utf-8") as f:
        gis = json.load(f)
    prov_geoms = [wkb.loads(bytes.fromhex(it["w"])) for it in gis["中国_省.shp"]]
    city_geoms = [wkb.loads(bytes.fromhex(it["w"])) for it in gis["中国_市.shp"]]
    county_geoms = [wkb.loads(bytes.fromhex(it["w"])) for it in gis["中国_县.shp"]]
    land_path = shapely_to_mpl_path(unary_union(prov_geoms))
    prov_paths = [p for p in (shapely_to_mpl_path(g) for g in prov_geoms) if p is not None]
    city_paths = [p for p in (shapely_to_mpl_path(g) for g in city_geoms) if p is not None]
    county_paths = [shapely_to_mpl_path(g) for g in county_geoms]
    return land_path, prov_paths, city_paths, county_paths


def get_ipcc_diverging_cmap():
    return LinearSegmentedColormap.from_list(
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


def get_ipcc_warm_seq_cmap():
    return LinearSegmentedColormap.from_list(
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


def setup_map_ax(ax, show_left=True, show_bottom=True, tick_fs=7.6, spine_lw=0.68):
    ax.set_xlim(114.5, 123.0)
    ax.set_ylim(27.0, 35.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")
    xticks = [115.0, 117.0, 119.0, 121.0]
    yticks = [28.0, 30.0, 32.0, 34.0]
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


def add_admin_overlays(ax, prov_paths, city_paths=None, prov_lw=0.58, city_lw=0.26):
    if city_paths:
        ax.add_collection(PatchCollection(
            [PathPatch(p) for p in city_paths],
            facecolor="none", edgecolor="#555555", linewidths=city_lw, linestyles="--", alpha=0.72, zorder=4
        ))
    ax.add_collection(PatchCollection(
        [PathPatch(p) for p in prov_paths],
        facecolor="none", edgecolor="#1E1E1E", linewidths=prov_lw, linestyles="-", alpha=1.0, zorder=5
    ))


def draw_county_map(ax, county_paths, values, cmap_obj, norm, prov_paths, prov_lw=0.60, cnty_lw=0.18):
    patches, colors = [], []
    for p, val in zip(county_paths, values):
        if p is not None:
            patches.append(PathPatch(p))
            colors.append(cmap_obj(norm(val)) if np.isfinite(val) else NODATA_RGBA)
    pc = PatchCollection(patches, facecolors=colors, edgecolors="#686868", linewidths=cnty_lw, zorder=3)
    ax.add_collection(pc)
    ax.add_collection(PatchCollection(
        [PathPatch(p) for p in prov_paths],
        facecolor="none", edgecolor="#1E1E1E", linewidths=prov_lw, zorder=5
    ))


# ==============================================================================
# Automated Collision, Font-Size (/Tf >= 6.0 pt @ 17 cm) & 3-Engine Pixel Audit
# ==============================================================================
def bbox_gap_px(b1, b2):
    dx = max(0.0, b1.x0 - b2.x1, b2.x0 - b1.x1)
    dy = max(0.0, b1.y0 - b2.y1, b2.y0 - b1.y1)
    if dx == 0.0 and dy == 0.0:
        ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        return -min(ox, oy)
    return math.hypot(dx, dy)


def collect_text_bboxes(fig, renderer):
    items = []
    seen = set()
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible():
            continue
        s = t.get_text().strip()
        if not s:
            continue
        bb = t.get_window_extent(renderer=renderer)
        if bb.width <= 0.5 or bb.height <= 0.5:
            continue
        key = (round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1), s)
        if key in seen:
            continue
        seen.add(key)
        s_nomath = re.sub(r"\$[^$]*\$", "", s)
        if re.search(r"(?<![A-Za-z0-9])-\d", s_nomath):
            raise AssertionError(f"Forbidden ASCII hyphen minus found in plain label: {s!r}")
        items.append((s.replace("\n", " / "), bb, float(t.get_fontsize())))
    return items


def audit_figure_geometry(fig, fig_name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.canvas.get_width_height()
    assert w_px == 4016, f"{fig_name}: expected width 4016 px (17 cm @ 600 DPI), got {w_px}"

    texts = collect_text_bboxes(fig, renderer)
    min_text_gap = float("inf")
    nearest_pair = None
    min_edge_margin = float("inf")

    for lbl, bb, fs in texts:
        margin = min(bb.x0, bb.y0, w_px - bb.x1, h_px - bb.y1)
        if margin < min_edge_margin:
            min_edge_margin = margin
        assert margin >= 10.0, f"{fig_name}: text {lbl!r} too close to canvas edge ({margin:.2f} px)!"

    for (l1, b1, _), (l2, b2, _) in itertools.combinations(texts, 2):
        g = bbox_gap_px(b1, b2)
        if g < min_text_gap:
            min_text_gap = g
            nearest_pair = f"{l1!r} <-> {l2!r}"
        assert g >= 12.0, f"{fig_name}: text-text clearance < 12 px ({g:.2f} px) between {l1!r} and {l2!r}!"

    min_spine_gap = float("inf")
    nearest_spine = None
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        ax_bb = ax.get_window_extent(renderer=renderer)
        edges = [
            ("left", matplotlib.transforms.Bbox.from_extents(ax_bb.x0 - 0.5, ax_bb.y0, ax_bb.x0 + 0.5, ax_bb.y1)),
            ("right", matplotlib.transforms.Bbox.from_extents(ax_bb.x1 - 0.5, ax_bb.y0, ax_bb.x1 + 0.5, ax_bb.y1)),
            ("bottom", matplotlib.transforms.Bbox.from_extents(ax_bb.x0, ax_bb.y0 - 0.5, ax_bb.x1, ax_bb.y0 + 0.5)),
            ("top", matplotlib.transforms.Bbox.from_extents(ax_bb.x0, ax_bb.y1 - 0.5, ax_bb.x1, ax_bb.y1 + 0.5)),
        ]
        for lbl, tb, _ in texts:
            for ename, eb in edges:
                g = bbox_gap_px(tb, eb)
                if g < min_spine_gap:
                    min_spine_gap = g
                    nearest_spine = f"{lbl!r} <-> ax_spine_{ename}"
                assert g >= 10.0, f"{fig_name}: text {lbl!r} clearance < 10 px to axis {ename} spine ({g:.2f} px)!"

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


def extract_pdf_tf_sizes_and_fonts(pdf_path):
    raw = open(pdf_path, "rb").read()
    tf_sizes = set()
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        chunk = m.group(1)
        try:
            dec = zlib.decompress(chunk).decode("latin1", errors="ignore")
        except Exception:
            dec = chunk.decode("latin1", errors="ignore")
        for fm in re.finditer(r"/F\d+\s+([0-9]+(?:\.[0-9]+)?)\s+Tf", dec):
            val = round(float(fm.group(1)), 2)
            if val > 0:
                tf_sizes.add(val)
        for tm in re.finditer(r"([0-9]+(?:\.[0-9]+)?)\s+0\s+0\s+([0-9]+(?:\.[0-9]+)?)\s+[-0-9.]+\s+[-0-9.]+\s+Tm", dec):
            sy = round(float(tm.group(2)), 2)
            if 1.0 < sy < 50.0:
                tf_sizes.add(sy)

    pdffonts_out = ""
    if shutil.which("pdffonts"):
        proc = subprocess.run(["pdffonts", pdf_path], capture_output=True, text=True, check=True)
        pdffonts_out = proc.stdout.strip()
        lines = pdffonts_out.splitlines()[2:]
        assert len(lines) > 0, f"No fonts embedded in {pdf_path}!"
        for ln in lines:
            assert " yes " in ln, f"Unembedded font detected in {pdf_path}: {ln}"

    sorted_sizes = sorted(tf_sizes)
    if sorted_sizes:
        assert min(sorted_sizes) >= 6.0, f"{pdf_path}: PDF /Tf size below 6.0 pt at 17 cm: {sorted_sizes}"
    return {"pdf_tf_sizes_pt": sorted_sizes, "min_pdf_pt_at_17cm": min(sorted_sizes) if sorted_sizes else None, "pdffonts": pdffonts_out}


def audit_3engine_600dpi_renders(png_path, pdf_path, fig_name):
    im_png = np.asarray(Image.open(png_path).convert("RGB"))
    h_px, w_px, _ = im_png.shape
    assert w_px == 4016, f"{fig_name} PNG width {w_px} != 4016"

    def white_margins(arr):
        non_white = np.any(arr < 250, axis=2)
        ys, xs = np.where(non_white)
        return {
            "left_px": int(xs.min()),
            "right_px": int(arr.shape[1] - 1 - xs.max()),
            "top_px": int(ys.min()),
            "bottom_px": int(arr.shape[0] - 1 - ys.max()),
        }

    res = {
        "png_600dpi": {"size": f"{w_px}x{h_px}", "margins": white_margins(im_png)},
    }
    for side, mv in res["png_600dpi"]["margins"].items():
        assert mv >= 10, f"{fig_name} PNG {side} white margin {mv} px < 10 px!"

    with tempfile.TemporaryDirectory(prefix="pdf_audit_") as td:
        if shutil.which("pdftoppm"):
            p_pref = os.path.join(td, "poppler")
            subprocess.run(["pdftoppm", "-png", "-r", "600", "-singlefile", pdf_path, p_pref], check=True)
            im_pop = np.asarray(Image.open(p_pref + ".png").convert("RGB"))
            m_pop = white_margins(im_pop)
            for side, mv in m_pop.items():
                assert mv >= 10, f"{fig_name} Poppler PDF {side} white margin {mv} px < 10 px!"
            hc, wc = min(h_px, im_pop.shape[0]), min(w_px, im_pop.shape[1])
            mad_pop = float(np.mean(np.abs(im_png[:hc, :wc].astype(np.float32) - im_pop[:hc, :wc].astype(np.float32))))
            res["poppler_pdf_600dpi"] = {"size": f"{im_pop.shape[1]}x{im_pop.shape[0]}", "margins": m_pop, "mean_abs_diff_vs_png": round(mad_pop, 3)}

        if shutil.which("mutool"):
            m_out = os.path.join(td, "mupdf.png")
            subprocess.run(["mutool", "draw", "-r", "600", "-o", m_out, pdf_path, "1"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            im_mu = np.asarray(Image.open(m_out).convert("RGB"))
            m_mu = white_margins(im_mu)
            for side, mv in m_mu.items():
                assert mv >= 10, f"{fig_name} MuPDF {side} white margin {mv} px < 10 px!"
            hc, wc = min(h_px, im_mu.shape[0]), min(w_px, im_mu.shape[1])
            mad_mu = float(np.mean(np.abs(im_png[:hc, :wc].astype(np.float32) - im_mu[:hc, :wc].astype(np.float32))))
            res["mupdf_pdf_600dpi"] = {"size": f"{im_mu.shape[1]}x{im_mu.shape[0]}", "margins": m_mu, "mean_abs_diff_vs_png": round(mad_mu, 3)}

    return res


def save_and_audit(fig, fig_name):
    png_p = os.path.join(APP_CAND_DIR, f"{fig_name}.png")
    pdf_p = os.path.join(APP_CAND_DIR, f"{fig_name}.pdf")
    geom_audit = audit_figure_geometry(fig, fig_name)
    fig.savefig(png_p, dpi=DPI, facecolor="white")
    fig.savefig(pdf_p, format="pdf", dpi=DPI, facecolor="white")
    plt.close(fig)
    im_chk = Image.open(png_p)
    dpi_meta = im_chk.info.get("dpi", (0, 0))
    assert round(dpi_meta[0]) == 600 and round(dpi_meta[1]) == 600
    pdf_audit = extract_pdf_tf_sizes_and_fonts(pdf_p)
    render_audit = audit_3engine_600dpi_renders(png_p, pdf_p, fig_name)
    return {
        "png_path": f"EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi/{fig_name}.png",
        "pdf_path": f"EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi/{fig_name}.pdf",
        "png_sha256": sha256_of(png_p),
        "pdf_sha256": sha256_of(pdf_p),
        "png_bytes": os.path.getsize(png_p),
        "pdf_bytes": os.path.getsize(pdf_p),
        "geometry_audit": geom_audit,
        "pdf_font_audit": pdf_audit,
        "three_engine_render_audit": render_audit,
    }


# ==============================================================================
# Individual Figure Builders (Fig. S1 – Fig. S6)
# ==============================================================================
def build_fig_s1(land_path, prov_paths, city_paths):
    npz_p = os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Appendix_S1_S2_S3_Native.npz")
    s_npz = np.load(npz_p)
    s1_lon = s_npz["s1_lon"].astype(np.float64)
    s1_lat = s_npz["s1_lat"].astype(np.float64)
    t3_raw = s_npz["t_3step"].astype(np.float64)
    trk_raw = s_npz["t_rk"].astype(np.float64)

    min_3s, max_3s = float(np.nanmin(t3_raw)), float(np.nanmax(t3_raw))
    min_rk, max_rk = float(np.nanmin(trk_raw)), float(np.nanmax(trk_raw))
    diff_raw = t3_raw - trk_raw
    min_df, max_df = float(np.nanmin(diff_raw)), float(np.nanmax(diff_raw))

    t3 = fill_coastal_fringe(t3_raw)
    trk = fill_coastal_fringe(trk_raw)
    tdiff = t3 - trk

    base_therm = plt.get_cmap("RdYlBu_r")
    cmap_temp = LinearSegmentedColormap.from_list("EP_Thermal_Soft", base_therm(np.linspace(0.04, 0.96, 256)))
    cmap_diff = get_ipcc_diverging_cmap()

    fig = plt.figure(figsize=(W_IN, 8.85 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 3, left=0.072, right=0.980, top=0.912, bottom=0.360, wspace=0.068)

    dx = 0.5 * abs(s1_lon[1] - s1_lon[0])
    dy = 0.5 * abs(s1_lat[1] - s1_lat[0])
    extent = [float(s1_lon.min() - dx), float(s1_lon.max() + dx), float(s1_lat.min() - dy), float(s1_lat.max() + dy)]
    norm_temp = Normalize(vmin=-4.0, vmax=12.0)
    norm_diff = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0)

    panels = [
        ("(a)", t3, cmap_temp, norm_temp, f"3-Step (min = {fmt_minus(min_3s, 2)} \u00b0C)"),
        ("(b)", trk, cmap_temp, norm_temp, f"RK (min = {fmt_minus(min_rk, 2)} \u00b0C)"),
        ("(c)", tdiff, cmap_diff, norm_diff, "3-Step \u2212 RK"),
    ]

    axes = []
    for idx, (plabel, arr, cmap_obj, norm, title_txt) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        setup_map_ax(ax, show_left=(idx == 0), show_bottom=True, tick_fs=7.6)
        im = ax.imshow(
            arr, origin="lower", extent=extent, cmap=cmap_obj, norm=norm,
            interpolation="bilinear" if idx < 2 else "nearest", alpha=0.95, zorder=2
        )
        im.set_clip_path(PathPatch(land_path, transform=ax.transData))
        add_admin_overlays(ax, prov_paths, city_paths)
        ax.set_title(title_txt, fontsize=8.3, fontweight="bold", pad=5.0, color="#111111")
        axes.append(ax)

    for idx, plabel in enumerate(["(a)", "(b)", "(c)"]):
        pos = axes[idx].get_position()
        fig.text(0.5 * (pos.x0 + pos.x1), 0.282, plabel, fontsize=9.4, fontweight="bold", ha="center", va="top", color="#111111")

    x0_ab = axes[0].get_position().x0 + 0.018
    x1_ab = axes[1].get_position().x1 - 0.018
    cax1 = fig.add_axes([x0_ab, 0.190, x1_ab - x0_ab, 0.024])
    cb1 = fig.colorbar(ScalarMappable(norm=norm_temp, cmap=cmap_temp), cax=cax1, orientation="horizontal", extend="both")
    cb1.set_ticks([-4, -2, 0, 2, 4, 6, 8, 10, 12])
    cb1.set_ticklabels(["\u22124", "\u22122", "0", "2", "4", "6", "8", "10", "12"])
    cb1.ax.tick_params(labelsize=7.6, length=2.5, width=0.65, pad=2.0)
    cb1.outline.set_linewidth(0.65)
    cb1.set_label("2-m air temperature (\u00b0C)", fontsize=8.3, labelpad=3.0, color="#111111")

    x0_c = axes[2].get_position().x0 + 0.005
    x1_c = axes[2].get_position().x1 - 0.005
    cax2 = fig.add_axes([x0_c, 0.190, x1_c - x0_c, 0.024])
    cb2 = fig.colorbar(ScalarMappable(norm=norm_diff, cmap=cmap_diff), cax=cax2, orientation="horizontal", extend="both")
    cb2.set_ticks([-3.0, -1.5, 0.0, 1.5, 3.0])
    cb2.set_ticklabels(["\u22123", "\u22121.5", "0", "+1.5", "+3"])
    cb2.ax.tick_params(labelsize=7.6, length=2.5, width=0.65, pad=2.0)
    cb2.outline.set_linewidth(0.65)
    cb2.set_label("Difference, 3-Step \u2212 RK (\u00b0C)", fontsize=8.3, labelpad=3.0, color="#111111")

    h_prov = mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.25, label="Provincial boundary")
    h_city = mlines.Line2D([], [], color="#555555", linestyle="--", linewidth=0.90, label="City boundary")
    fig.legend(handles=[h_prov, h_city], loc="lower center", bbox_to_anchor=(0.50, 0.012), ncol=2, frameon=False, fontsize=8.0, columnspacing=1.8, handletextpad=0.5)

    stats = {
        "scenario_timestamp_utc": "2025-01-15 02:00 UTC",
        "netcdf_hour_index": 338,
        "valid_cells": int(np.isfinite(t3_raw).sum()),
        "t_3step_min_max_degC": [round(min_3s, 4), round(max_3s, 4)],
        "t_rk_min_max_degC": [round(min_rk, 4), round(max_rk, 4)],
        "diff_3step_minus_rk_min_max_degC": [round(min_df, 4), round(max_df, 4)],
    }
    return save_and_audit(fig, "FigS1"), stats


def build_fig_s2(land_path, prov_paths, city_paths):
    lc_p = os.path.join(OUT_ROOT, "EP_LandCover_9Prov_851x851.npz")
    pz_p = os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz")
    lc = np.load(lc_p)
    pz = np.load(pz_p)
    is_land_9prov = reshape_grid(pz["lon"].astype(np.float64), pz["lat"].astype(np.float64), pz["is_land_9prov"].astype(np.float64)) > 0.5

    s2_lon = lc["s2_lon"].astype(np.float64)
    s2_lat = lc["s2_lat"].astype(np.float64)
    dx = 0.5 * abs(s2_lon[1] - s2_lon[0])
    dy = 0.5 * abs(s2_lat[1] - s2_lat[0])
    extent = [float(s2_lon.min() - dx), float(s2_lon.max() + dx), float(s2_lat.min() - dy), float(s2_lat.max() + dy)]

    configs = [
        ("cropland_frac",  "YlOrBr",  "(a) Cropland"),
        ("forest_frac",    "Greens",  "(b) Forest"),
        ("building_frac",  "Reds",    "(c) Building"),
        ("water_frac",     "Blues",   "(d) Water"),
        ("traffic_frac",   "Oranges", "(e) Traffic"),
        ("barren_frac",    "Greys",   "(f) Barren"),
        ("grassland_frac", "YlGn",    "(g) Grassland"),
        ("shrubland_frac", "BuGn",    "(h) Shrubland"),
        ("wetland_frac",   "PuBuGn",  "(i) Wetland"),
    ]

    arrs = [lc[k].astype(np.float64) for k, _, _ in configs]
    s_sum = np.sum(arrs, axis=0)
    fin_mask = np.isfinite(s_sum)
    assert int(fin_mask.sum()) == 564009, f"Expected 564,009 valid land cells, got {int(fin_mask.sum())}"
    assert np.array_equal(fin_mask, is_land_9prov), "SinoLC-1 valid land mask does not match ❀47 is_land_9prov!"
    max_sum_err = float(np.max(np.abs(s_sum[fin_mask] - 1.0)))
    assert max_sum_err < 1e-5, f"9-class fraction sum deviates from 1.0: max_err={max_sum_err}"

    fig = plt.figure(figsize=(W_IN, 17.2 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(3, 3, left=0.072, right=0.925, top=0.960, bottom=0.106, wspace=0.255, hspace=0.175)
    norm_lc = Normalize(vmin=0.0, vmax=1.0)

    class_means = {}
    for idx, (key, cmap_name, title) in enumerate(configs):
        r_i, c_i = divmod(idx, 3)
        ax = fig.add_subplot(gs[r_i, c_i])
        arr = lc[key].astype(np.float64)
        class_means[key] = round(float(np.nanmean(arr)), 6)

        base_cm = plt.get_cmap(cmap_name)
        cm_soft = LinearSegmentedColormap.from_list(f"ep_{key}", base_cm(np.linspace(0.0, 0.88, 256)))
        cm_soft.set_bad("#FFFFFF")

        setup_map_ax(ax, show_left=(c_i == 0), show_bottom=(r_i == 2), tick_fs=7.5)
        im = ax.imshow(arr, origin="lower", extent=extent, cmap=cm_soft, norm=norm_lc, interpolation="nearest", zorder=2)
        im.set_clip_path(PathPatch(land_path, transform=ax.transData))
        add_admin_overlays(ax, prov_paths, city_paths, prov_lw=0.55, city_lw=0.24)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=4.2, color="#111111")

        cax = inset_axes(
            ax, width="4.5%", height="100%", loc="lower left",
            bbox_to_anchor=(1.035, 0.0, 1.0, 1.0), bbox_transform=ax.transAxes, borderpad=0
        )
        cb = fig.colorbar(ScalarMappable(norm=norm_lc, cmap=cm_soft), cax=cax, orientation="vertical")
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_ticklabels(["0", "0.5", "1"])
        cb.ax.tick_params(labelsize=7.2, length=2.0, width=0.58, pad=1.6, colors="#111111")
        cb.outline.set_linewidth(0.58)
        cb.outline.set_edgecolor("#222222")

    fig.text(0.50, 0.056, "Colorbar scale: Land-cover area fraction (0\u20131)", fontsize=8.4, ha="center", va="center", color="#111111")
    h_prov = mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.25, label="Provincial boundary")
    h_city = mlines.Line2D([], [], color="#555555", linestyle="--", linewidth=0.90, label="City boundary")
    fig.legend(handles=[h_prov, h_city], loc="lower center", bbox_to_anchor=(0.50, 0.008), ncol=2, frameon=False, fontsize=8.0, columnspacing=1.8, handletextpad=0.5)

    stats = {
        "valid_land_cells": int(fin_mask.sum()),
        "nan_ocean_outside_cells": int((~fin_mask).sum()),
        "exact_match_with_47_is_land_9prov": True,
        "fraction_sum_min_max": [round(float(np.min(s_sum[fin_mask])), 6), round(float(np.max(s_sum[fin_mask])), 6)],
        "max_abs_deviation_from_unity": round(max_sum_err, 8),
        "domain_mean_fraction_by_class": class_means,
    }
    return save_and_audit(fig, "FigS2"), stats


def build_fig_s3():
    npz_p = os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Appendix_S1_S2_S3_Native.npz")
    npz = np.load(npz_p)
    y_obs = npz["s3_obs"].astype(np.float64)
    y_rf = npz["s3_rf"].astype(np.float64)
    y_cb = npz["s3_cb"].astype(np.float64)
    assert len(y_obs) == 338132

    vmax_axis = 300.0
    bins = 150
    edges = np.linspace(0.0, vmax_axis, bins + 1)
    H1, _, _ = np.histogram2d(y_obs, y_rf, bins=[edges, edges])
    H2, _, _ = np.histogram2d(y_obs, y_cb, bins=[edges, edges])
    cmax = max(H1.max(), H2.max())
    norm = LogNorm(vmin=1, vmax=cmax)

    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 7.9 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.095, right=0.878, bottom=0.165, top=0.955, wspace=0.095)

    panel_specs = [
        (axes[0], y_rf, "(a)", "RF"),
        (axes[1], y_cb, "(b)", "CatBoost"),
    ]

    metrics_out = {"n_hourly_samples": int(len(y_obs))}
    last_mesh = None
    for idx, (ax, y_pred, tag, mname) in enumerate(panel_specs):
        r2 = float(1.0 - np.sum((y_obs - y_pred) ** 2) / np.sum((y_obs - np.mean(y_obs)) ** 2))
        rmse = float(np.sqrt(np.mean((y_obs - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_obs - y_pred)))
        slope, intercept = np.polyfit(y_obs, y_pred, 1)
        metrics_out[mname] = {
            "R2": round(r2, 4),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "slope": round(float(slope), 4),
            "intercept": round(float(intercept), 4),
        }

        _, _, _, mesh = ax.hist2d(y_obs, y_pred, bins=[edges, edges], cmap="viridis", norm=norm, cmin=1, zorder=2)
        last_mesh = mesh

        ax.plot([0, vmax_axis], [0, vmax_axis], color="#1A1A1A", ls="--", lw=1.1, zorder=4)
        x_line = np.array([0.0, vmax_axis])
        ax.plot(x_line, slope * x_line + intercept, color="#D62728", ls="-", lw=1.35, zorder=5)

        stats_text = (
            f"Y = {slope:.2f}X + {intercept:.2f}\n"
            f"$R^2$ = {r2:.2f}\n"
            f"RMSE = {rmse:.2f} \u03bcg/m\u00b3\n"
            f"MAE = {mae:.2f} \u03bcg/m\u00b3"
        )
        ax.text(
            0.038, 0.962, stats_text, transform=ax.transAxes, fontsize=8.0,
            va="top", ha="left", linespacing=1.28, color="#111111",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#9AA5B1", alpha=0.95, lw=0.65),
            zorder=6,
        )
        ax.text(0.945, 0.055, tag, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right", color="#111111", zorder=6)

        ax.set_xlim(0, vmax_axis)
        ax.set_ylim(0, vmax_axis)
        ticks = np.arange(0, 301, 50)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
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

    cax = fig.add_axes([0.894, 0.165, 0.018, 0.790])
    cbar = fig.colorbar(last_mesh, cax=cax)
    cbar.set_ticks([1, 10, 100, 1000])
    cbar.set_ticklabels([r"$10^0$", r"$10^1$", r"$10^2$", r"$10^3$"])
    cbar.set_label("Sample Frequency (Count)", fontsize=8.4, fontweight="bold", labelpad=5.5, color="#111111")
    cbar.ax.tick_params(labelsize=8.2, width=0.68, length=2.6, pad=2.0)
    cbar.ax.tick_params(which="minor", length=1.5, width=0.50)
    cbar.outline.set_linewidth(0.72)

    return save_and_audit(fig, "FigS3"), metrics_out


def compute_figs4_monthly_from_locked47():
    st44_csv = os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv")
    df_sc = pd.read_csv(st44_csv)
    df_sc["month"] = pd.to_datetime(df_sc["date"]).dt.month
    canonical_44_df = df_sc[["site_code", "lon", "lat"]].drop_duplicates().sort_values("site_code").reset_index(drop=True)
    assert len(canonical_44_df) == 44
    canonical_44_set = set(canonical_44_df["site_code"].tolist())

    if os.path.exists(CUBE_H_PATH) and os.path.exists(DATES_JSON_PATH) and os.path.exists(HOURLY_PARQUET_PATH):
        NY = NX = 851
        LON_1D = np.round(np.linspace(114.5, 123.0, NX), 3)
        LAT_1D = np.round(np.linspace(27.0, 35.5, NY), 3)
        grid_xy = np.column_stack([np.tile(LON_1D, NY), np.repeat(LAT_1D, NX)]).astype(np.float64)

        cube_h = np.load(CUBE_H_PATH, mmap_mode="r")
        dlist = json.load(open(DATES_JSON_PATH, "r", encoding="utf-8"))["dates"]
        assert len(dlist) == 365 and dlist[0] == "2025-01-01"

        odf = pd.read_parquet(HOURLY_PARQUET_PATH, columns=["site_code", "lon", "lat", "date", "pm25_hourly"])
        odf["dt"] = pd.to_datetime(odf["date"])
        odf["date_iso"] = odf["dt"].dt.strftime("%Y-%m-%d")
        odf["month"] = odf["dt"].dt.month
        dobs = odf.groupby(["site_code", "lon", "lat", "month", "date_iso"], as_index=False)["pm25_hourly"].mean()
        dobs.rename(columns={"pm25_hourly": "pm25_daily"}, inplace=True)
        del odf

        iy = np.clip(np.rint((dobs["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
        ix = np.clip(np.rint((dobs["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
        dobs["pid"] = iy * NX + ix

        tr_obs = dobs[~dobs["site_code"].isin(canonical_44_set)]
        te_obs = dobs[dobs["site_code"].isin(canonical_44_set)].copy()
        assert tr_obs["site_code"].nunique() == 254

        tr_by_d = {d: g for d, g in tr_obs.groupby("date_iso")}
        te_by_d = {d: g for d, g in te_obs.groupby("date_iso")}

        m_sum = np.zeros((12, NY * NX), dtype=np.float64)
        m_cnt = np.zeros(12, dtype=np.int64)
        eval_rows = []
        kdtree_cache = {}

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
                    ku = min(15, len(gs))
                    tree = cKDTree(np.column_stack([gs["lon"].values, gs["lat"].values]))
                    dist, nni = tree.query(grid_xy, k=ku, workers=-1)
                    wr = 1.0 / (dist ** 2 + 1e-12)
                    kdtree_cache[skey] = (nni.astype(np.int32), wr / np.sum(wr, axis=1, keepdims=True))
                nni, wn = kdtree_cache[skey]
                res = gs["pm25_daily"].values - vh[gs["pid"].values]
                v_rfidw = np.clip(vh + np.sum(wn * res[nni], axis=1), 0.0, 300.0)
            else:
                v_rfidw = vh.copy()

            m_sum[mn] += v_rfidw
            m_cnt[mn] += 1
            if (idx + 1) % 60 == 0 or idx + 1 == 365:
                print(f"    -> [FigS4 IDW] Day {idx+1}/365 ({ds}) done", flush=True)

            gte = te_by_d.get(ds)
            if gte is not None and not gte.empty:
                te_pids = gte["pid"].values
                sub = gte[["site_code", "lon", "lat", "month", "date_iso", "pm25_daily"]].copy()
                sub["raw_h_grid"] = vh[te_pids]
                sub["rfidw_grid"] = v_rfidw[te_pids]
                eval_rows.append(sub)

        monthly_grids = (m_sum / m_cnt[:, None]).reshape(12, NY, NX).astype(np.float32)
        eval_df = pd.concat(eval_rows, ignore_index=True)
        assert len(eval_df) == 14808

        np.savez_compressed(
            os.path.join(APP_CAND_DIR, "EP_FigS4_Locked47_Canonical44_Monthly.npz"),
            lon_1d=LON_1D.astype(np.float32),
            lat_1d=LAT_1D.astype(np.float32),
            monthly_rfidw_12x851x851=monthly_grids,
        )

        obs_all = eval_df["pm25_daily"].values
        raw_all = eval_df["raw_h_grid"].values
        idw_all = eval_df["rfidw_grid"].values
        rmse_raw = float(np.sqrt(np.mean((obs_all - raw_all) ** 2)))
        rmse_idw = float(np.sqrt(np.mean((obs_all - idw_all) ** 2)))
        r2_idw = float(1.0 - np.sum((obs_all - idw_all) ** 2) / np.sum((obs_all - obs_all.mean()) ** 2))
        rel_imp = (rmse_raw - rmse_idw) / rmse_raw * 100.0

        monthly_stats = []
        for mn in range(1, 13):
            mdf = eval_df[eval_df["month"] == mn]
            o_m = mdf["pm25_daily"].values
            p_m = mdf["rfidw_grid"].values
            r2_m = float(1.0 - np.sum((o_m - p_m) ** 2) / np.sum((o_m - o_m.mean()) ** 2))
            rmse_m = float(np.sqrt(np.mean((o_m - p_m) ** 2)))
            nmb_m = float(np.sum(p_m - o_m) / np.sum(o_m) * 100.0)
            monthly_stats.append({
                "month": mn,
                "n_station_days": int(len(mdf)),
                "n_active_sites": int(mdf["site_code"].nunique()),
                "R2": round(r2_m, 4),
                "RMSE": round(rmse_m, 4),
                "NMB_pct": round(nmb_m, 4),
            })

        station_monthly_obs = (
            eval_df.groupby(["month", "site_code", "lon", "lat"], as_index=False)["pm25_daily"].mean()
        )
        return LON_1D, LAT_1D, monthly_grids, canonical_44_df, station_monthly_obs, monthly_stats, {
            "source": "live_locked47_cube",
            "total_station_days": int(len(eval_df)),
            "annual_raw_h_grid_RMSE": round(rmse_raw, 4),
            "annual_rfidw_grid_RMSE": round(rmse_idw, 4),
            "annual_rfidw_grid_R2": round(r2_idw, 4),
            "same_grid_RMSE_reduction_pct": round(rel_imp, 2),
        }

    assert FALLBACK_S4_GRID_NPZ and os.path.exists(FALLBACK_S4_GRID_NPZ), "Missing live ❀47 cube and no fallback NPZ!"
    fb = np.load(FALLBACK_S4_GRID_NPZ)
    audit60_p = os.path.join(OUT_ROOT, "EP_Main_Sealed_Manifest_and_Appendix_Audit.json")
    a60 = json.load(open(audit60_p, "r", encoding="utf-8"))["appendix_audit"]["FigS4_Canonical44_Locked47_audit"]
    monthly_stats = []
    for m in a60["monthly_4definitions_locked47_canonical44"]:
        d1 = m["Def1_Pooled_StationDays"]
        monthly_stats.append({
            "month": m["month"],
            "n_station_days": m["n_station_days"],
            "n_active_sites": m["n_active_sites"],
            "R2": d1["R2"],
            "RMSE": d1["RMSE"],
            "NMB_pct": d1["NMB_pct"],
        })
    station_monthly_obs = df_sc.groupby(["month", "site_code", "lon", "lat"], as_index=False)["obs_daily"].mean()
    station_monthly_obs.rename(columns={"obs_daily": "pm25_daily"}, inplace=True)
    return fb["lon_1d"], fb["lat_1d"], fb["monthly_rfidw_12x851x851"], canonical_44_df, station_monthly_obs, monthly_stats, {
        "source": "fallback_dryrun",
        "total_station_days": 14808,
        "annual_raw_h_grid_RMSE": 9.2231,
        "annual_rfidw_grid_RMSE": 7.3620,
        "annual_rfidw_grid_R2": 0.9035,
        "same_grid_RMSE_reduction_pct": 20.18,
    }


def build_fig_s4(land_path, prov_paths, city_paths):
    lon_1d, lat_1d, m_grids, can44_df, st_m_obs, m_stats, s4_summary = compute_figs4_monthly_from_locked47()
    assert sum(x["n_station_days"] for x in m_stats) == 14808

    raw_spec = plt.get_cmap("Spectral_r")(np.linspace(0.03, 0.97, 256))
    soft_rgb = 0.90 * raw_spec[:, :3] + 0.10 * 1.0
    cmap_monthly = LinearSegmentedColormap.from_list("EP_Monthly_Soft", soft_rgb)
    norm_m = Normalize(vmin=10.0, vmax=100.0)

    dx = 0.5 * abs(float(lon_1d[1] - lon_1d[0]))
    dy = 0.5 * abs(float(lat_1d[1] - lat_1d[0]))
    extent = [float(lon_1d.min() - dx), float(lon_1d.max() + dx), float(lat_1d.min() - dy), float(lat_1d.max() + dy)]

    fig = plt.figure(figsize=(W_IN, 22.4 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(4, 3, left=0.074, right=0.978, top=0.948, bottom=0.122, wspace=0.112, hspace=0.265)

    for idx in range(12):
        r_i, c_i = divmod(idx, 3)
        mn = idx + 1
        st_info = m_stats[idx]
        plabel = f"({chr(ord('a') + idx)})"
        m_abbr = calendar.month_abbr[mn]

        ax = fig.add_subplot(gs[r_i, c_i])
        setup_map_ax(ax, show_left=(c_i == 0), show_bottom=(r_i == 3), tick_fs=7.5)
        arr = fill_coastal_fringe(m_grids[idx].astype(np.float64))
        im = ax.imshow(arr, origin="lower", extent=extent, cmap=cmap_monthly, norm=norm_m, interpolation="bilinear", alpha=0.95, zorder=2)
        im.set_clip_path(PathPatch(land_path, transform=ax.transData))
        add_admin_overlays(ax, prov_paths, city_paths, prov_lw=0.52, city_lw=0.23)

        sub_obs = st_m_obs[st_m_obs["month"] == mn]
        active_set = set(sub_obs["site_code"].tolist())
        inactive_df = can44_df[~can44_df["site_code"].isin(active_set)]

        ax.scatter(
            sub_obs["lon"].values, sub_obs["lat"].values,
            c=sub_obs["pm25_daily"].values, cmap=cmap_monthly, norm=norm_m,
            s=17, marker="o", edgecolors="#1F1F1F", linewidths=0.55, zorder=6
        )
        if len(inactive_df) > 0:
            ax.scatter(
                inactive_df["lon"].values, inactive_df["lat"].values,
                c="#D5D8DC", s=16, marker="X", edgecolors="#4A4A4A", linewidths=0.50, zorder=6
            )

        nmb_str = fmt_minus(st_info["NMB_pct"], 1, plus=True) + "%"
        header_txt = (
            f"$\\mathbf{{{plabel}\\ {m_abbr}}}$ ($n$ = {st_info['n_station_days']:,})\n"
            f"$R^2$={st_info['R2']:.2f}, RMSE={st_info['RMSE']:.2f}, NMB={nmb_str}"
        )
        ax.set_title(header_txt, fontsize=8.0, pad=3.8, linespacing=1.22, color="#111111")

    cax = fig.add_axes([0.16, 0.071, 0.70, 0.0115])
    cb = fig.colorbar(ScalarMappable(norm=norm_m, cmap=cmap_monthly), cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    cb.ax.tick_params(labelsize=7.6, length=2.5, width=0.65, pad=1.8)
    cb.outline.set_linewidth(0.65)
    cb.set_label(r"Monthly-mean $\mathrm{PM_{2.5}}$ concentration" + " (\u03bcg/m\u00b3)", fontsize=8.4, labelpad=2.8, color="#111111")

    h_act = mlines.Line2D([], [], color="none", marker="o", markerfacecolor="white", markeredgecolor="#1F1F1F", markeredgewidth=0.75, markersize=5.5, label="Active test stations (40\u201344/month)")
    h_inact = mlines.Line2D([], [], color="none", marker="X", markerfacecolor="#D5D8DC", markeredgecolor="#4A4A4A", markeredgewidth=0.65, markersize=5.5, label="Inactive test stations (0\u20134/month)")
    h_prov = mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.2, label="Provincial boundary")
    h_city = mlines.Line2D([], [], color="#555555", linestyle="--", linewidth=0.85, label="City boundary")
    fig.legend(handles=[h_act, h_inact, h_prov, h_city], loc="lower center", bbox_to_anchor=(0.50, 0.005), ncol=4, frameon=False, fontsize=7.5, columnspacing=0.95, handletextpad=0.4)

    s4_summary["monthly_pooled_metrics"] = m_stats
    return save_and_audit(fig, "FigS4"), s4_summary


def build_fig_s5(land_path, prov_paths, county_paths):
    pz = np.load(os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"))
    cdf = pd.read_csv(os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"))
    assert len(cdf) == len(county_paths) == 508

    lons = pz["lon"].astype(np.float64)
    lats = pz["lat"].astype(np.float64)
    pop_cons = pz["pop_conserved"].astype(np.float64)
    pop_dens = pz["pop_density_km2"].astype(np.float64)
    assert int((pop_cons > 0).sum()) == 504169
    assert abs(float(pop_cons.sum()) - 333451222.67) < 1.0

    dens_grid = reshape_grid(lons, lats, pop_dens)
    dens_plot = np.maximum(np.nan_to_num(dens_grid, nan=1.0), 1.0)

    pop_mask = (cdf["pop"].values > 0.0) & (cdf["n_pix"].values > 0)
    assert int(pop_mask.sum()) == 501 and int((~pop_mask).sum()) == 7

    bd_ne_all = np.full(508, np.nan, dtype=np.float64)
    bd_ne_all[pop_mask] = cdf["base_deaths_ne_all"].values[pop_mask].astype(np.float64)
    sum_ne_all = float(np.nansum(bd_ne_all))
    sum_ne_25p = float(cdf.loc[pop_mask, "base_deaths_ne_25plus"].sum())
    assert abs(sum_ne_all - 2426216.12) < 0.5 and abs(sum_ne_25p - 2404569.20) < 0.5

    cmap_pop = LinearSegmentedColormap.from_list(
        "EP_Pop_TealNavy",
        [(0.00, "#E8F2C2"), (0.24, "#B5E1B6"), (0.50, "#55B7C7"), (0.76, "#2B77B5"), (1.00, "#164A84")],
        N=512,
    )
    cmap_warm = get_ipcc_warm_seq_cmap()

    fig = plt.figure(figsize=(W_IN, 10.3 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 2, left=0.078, right=0.972, top=0.962, bottom=0.318, wspace=0.078)
    extent = [114.495, 123.005, 26.995, 35.505]

    ax_a = fig.add_subplot(gs[0, 0])
    setup_map_ax(ax_a, show_left=True, show_bottom=True, tick_fs=7.8)
    norm_pop = LogNorm(vmin=1.0, vmax=10000.0)
    im_a = ax_a.imshow(dens_plot, origin="lower", extent=extent, cmap=cmap_pop, norm=norm_pop, interpolation="nearest", zorder=2)
    im_a.set_clip_path(PathPatch(land_path, transform=ax_a.transData))
    add_admin_overlays(ax_a, prov_paths, city_paths=None, prov_lw=0.60)

    ax_b = fig.add_subplot(gs[0, 1])
    setup_map_ax(ax_b, show_left=False, show_bottom=True, tick_fs=7.8)
    norm_bd = Normalize(vmin=0.0, vmax=12000.0)
    draw_county_map(ax_b, county_paths, bd_ne_all, cmap_warm, norm_bd, prov_paths, prov_lw=0.60, cnty_lw=0.18)

    for ax, plabel in [(ax_a, "(a)"), (ax_b, "(b)")]:
        pos = ax.get_position()
        fig.text(0.5 * (pos.x0 + pos.x1), 0.250, plabel, fontsize=9.5, fontweight="bold", ha="center", va="top", color="#111111")

    pa = ax_a.get_position()
    cax_a = fig.add_axes([pa.x0 + 0.015, 0.166, pa.width - 0.030, 0.021])
    cb_a = fig.colorbar(ScalarMappable(norm=norm_pop, cmap=cmap_pop), cax=cax_a, orientation="horizontal", extend="max")
    cb_a.set_ticks([1, 10, 100, 1000, 10000])
    cb_a.set_ticklabels(["\u22641", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    cb_a.ax.tick_params(labelsize=8.2, length=2.5, width=0.65, pad=2.0)
    cb_a.ax.minorticks_on()
    cb_a.ax.tick_params(which="minor", length=1.4, width=0.48)
    cb_a.outline.set_linewidth(0.65)
    cb_a.set_label("Population density (persons/km\u00b2)", fontsize=8.4, labelpad=3.0, color="#111111")

    pb = ax_b.get_position()
    cax_b = fig.add_axes([pb.x0 + 0.015, 0.166, pb.width - 0.030, 0.021])
    cb_b = fig.colorbar(ScalarMappable(norm=norm_bd, cmap=cmap_warm), cax=cax_b, orientation="horizontal", extend="max")
    cb_b.set_ticks([0, 3000, 6000, 9000, 12000])
    cb_b.set_ticklabels(["0", "3,000", "6,000", "9,000", "12,000"])
    cb_b.ax.tick_params(labelsize=7.8, length=2.5, width=0.65, pad=2.0)
    cb_b.outline.set_linewidth(0.65)
    cb_b.set_label("Baseline non-accidental deaths (deaths/county)", fontsize=8.4, labelpad=3.0, color="#111111")

    h_prov = mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.25, label="Provincial boundary")
    h_cnty = mlines.Line2D([], [], color="#686868", linestyle="-", linewidth=0.75, label="County boundary")
    h_nodata = mpatches.Patch(facecolor=NODATA_RGBA, edgecolor="#686868", linewidth=0.6, label="No data (n = 7)")
    fig.legend(handles=[h_prov, h_cnty, h_nodata], loc="lower center", bbox_to_anchor=(0.50, 0.008), ncol=3, frameon=False, fontsize=8.0, columnspacing=1.6, handletextpad=0.5)

    stats = {
        "conserved_population_total": round(float(pop_cons.sum()), 2),
        "positive_population_pixels": int((pop_cons > 0).sum()),
        "valid_counties": int(pop_mask.sum()),
        "nodata_polygons": int((~pop_mask).sum()),
        "baseline_ne_all_age_sum": round(sum_ne_all, 2),
        "baseline_ne_25plus_sum": round(sum_ne_25p, 2),
        "county_ne_all_min_max": [round(float(np.nanmin(bd_ne_all)), 3), round(float(np.nanmax(bd_ne_all)), 3)],
    }
    return save_and_audit(fig, "FigS5"), stats


def build_fig_s6(prov_paths, county_paths):
    cdf = pd.read_csv(os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"))
    assert len(cdf) == len(county_paths) == 508

    pop = cdf["pop"].values.astype(np.float64)
    pop_mask = (pop > 0.0) & (cdf["n_pix"].values > 0)
    assert int(pop_mask.sum()) == 501 and int((~pop_mask).sum()) == 7

    lt_rate_h = np.full(508, np.nan, dtype=np.float64)
    lt_rate_diff = np.full(508, np.nan, dtype=np.float64)
    st_rate_h = np.full(508, np.nan, dtype=np.float64)
    st_rate_diff = np.full(508, np.nan, dtype=np.float64)

    lt_rate_h[pop_mask] = cdf.loc[pop_mask, "lt_s1_h"].values / pop[pop_mask] * 1e5
    lt_rate_diff[pop_mask] = (cdf.loc[pop_mask, "lt_s1_h"].values - cdf.loc[pop_mask, "lt_s1_d"].values) / pop[pop_mask] * 1e5
    st_rate_h[pop_mask] = cdf.loc[pop_mask, "st_s3_h"].values / pop[pop_mask] * 1e5
    st_rate_diff[pop_mask] = (cdf.loc[pop_mask, "st_s3_h"].values - cdf.loc[pop_mask, "st_s3_d"].values) / pop[pop_mask] * 1e5

    assert np.max(np.abs(lt_rate_h[pop_mask] - cdf.loc[pop_mask, "lt_s1_rate_h_100k"].values)) < 1e-4
    assert np.max(np.abs(lt_rate_diff[pop_mask] - cdf.loc[pop_mask, "lt_s1_rate_diff_100k"].values)) < 1e-4
    assert np.max(np.abs(st_rate_h[pop_mask] - cdf.loc[pop_mask, "st_s3_rate_h_100k"].values)) < 1e-4
    assert np.max(np.abs(st_rate_diff[pop_mask] - cdf.loc[pop_mask, "st_s3_rate_diff_100k"].values)) < 1e-4

    cmap_warm = get_ipcc_warm_seq_cmap()
    cmap_diff = get_ipcc_diverging_cmap()

    fig = plt.figure(figsize=(W_IN, 19.3 / 2.54), dpi=DPI)
    fig.patch.set_facecolor("white")
    gs_top = gridspec.GridSpec(1, 2, left=0.078, right=0.972, top=0.978, bottom=0.630, wspace=0.078)
    gs_bot = gridspec.GridSpec(1, 2, left=0.078, right=0.972, top=0.506, bottom=0.158, wspace=0.078)

    norm_lt_h = Normalize(vmin=100.0, vmax=260.0)
    norm_lt_df = TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=20.0)
    norm_st_h = Normalize(vmin=2.0, vmax=10.0)
    norm_st_df = TwoSlopeNorm(vmin=-1.2, vcenter=0.0, vmax=1.2)

    ax_a = fig.add_subplot(gs_top[0, 0])
    setup_map_ax(ax_a, show_left=True, show_bottom=True, tick_fs=7.8)
    draw_county_map(ax_a, county_paths, lt_rate_h, cmap_warm, norm_lt_h, prov_paths)

    ax_b = fig.add_subplot(gs_top[0, 1])
    setup_map_ax(ax_b, show_left=False, show_bottom=True, tick_fs=7.8)
    draw_county_map(ax_b, county_paths, lt_rate_diff, cmap_diff, norm_lt_df, prov_paths)

    ax_c = fig.add_subplot(gs_bot[0, 0])
    setup_map_ax(ax_c, show_left=True, show_bottom=True, tick_fs=7.8)
    draw_county_map(ax_c, county_paths, st_rate_h, cmap_warm, norm_st_h, prov_paths)

    ax_d = fig.add_subplot(gs_bot[0, 1])
    setup_map_ax(ax_d, show_left=False, show_bottom=True, tick_fs=7.8)
    draw_county_map(ax_d, county_paths, st_rate_diff, cmap_diff, norm_st_df, prov_paths)

    pa, pb = ax_a.get_position(), ax_b.get_position()
    y_lbl_top = pa.y0 - 0.030
    y_cb_top = pa.y0 - 0.068
    fig.text(0.5 * (pa.x0 + pa.x1), y_lbl_top, "(a)", fontsize=9.5, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pb.x0 + pb.x1), y_lbl_top, "(b)", fontsize=9.5, fontweight="bold", ha="center", va="top", color="#111111")

    cax_a = fig.add_axes([pa.x0 + 0.014, y_cb_top, pa.width - 0.028, 0.0125])
    cb_a = fig.colorbar(ScalarMappable(norm=norm_lt_h, cmap=cmap_warm), cax=cax_a, orientation="horizontal", extend="neither")
    cb_a.set_ticks([100, 140, 180, 220, 260])
    cb_a.ax.tick_params(labelsize=7.7, length=2.4, width=0.65, pad=1.8)
    cb_a.outline.set_linewidth(0.65)
    cb_a.set_label("Long-term mortality rate under H (deaths/100,000)", fontsize=8.2, labelpad=2.8, color="#111111")

    cax_b = fig.add_axes([pb.x0 + 0.014, y_cb_top, pb.width - 0.028, 0.0125])
    cb_b = fig.colorbar(ScalarMappable(norm=norm_lt_df, cmap=cmap_diff), cax=cax_b, orientation="horizontal", extend="max")
    cb_b.set_ticks([-20, -10, 0, 10, 20])
    cb_b.set_ticklabels(["\u221220", "\u221210", "0", "+10", "+20"])
    cb_b.ax.tick_params(labelsize=7.7, length=2.4, width=0.65, pad=1.8)
    cb_b.outline.set_linewidth(0.65)
    cb_b.set_label("Long-term rate difference, H \u2212 D (deaths/100,000)", fontsize=8.2, labelpad=2.8, color="#111111")

    pc_pos, pd_pos = ax_c.get_position(), ax_d.get_position()
    y_lbl_bot = pc_pos.y0 - 0.030
    y_cb_bot = pc_pos.y0 - 0.068
    fig.text(0.5 * (pc_pos.x0 + pc_pos.x1), y_lbl_bot, "(c)", fontsize=9.5, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pd_pos.x0 + pd_pos.x1), y_lbl_bot, "(d)", fontsize=9.5, fontweight="bold", ha="center", va="top", color="#111111")

    cax_c = fig.add_axes([pc_pos.x0 + 0.014, y_cb_bot, pc_pos.width - 0.028, 0.0125])
    cb_c = fig.colorbar(ScalarMappable(norm=norm_st_h, cmap=cmap_warm), cax=cax_c, orientation="horizontal", extend="neither")
    cb_c.set_ticks([2, 4, 6, 8, 10])
    cb_c.ax.tick_params(labelsize=7.7, length=2.4, width=0.65, pad=1.8)
    cb_c.outline.set_linewidth(0.65)
    cb_c.set_label("Short-term mortality rate under H (deaths/100,000)", fontsize=8.2, labelpad=2.8, color="#111111")

    cax_d = fig.add_axes([pd_pos.x0 + 0.014, y_cb_bot, pd_pos.width - 0.028, 0.0125])
    cb_d = fig.colorbar(ScalarMappable(norm=norm_st_df, cmap=cmap_diff), cax=cax_d, orientation="horizontal", extend="neither")
    cb_d.set_ticks([-1.2, -0.6, 0.0, 0.6, 1.2])
    cb_d.set_ticklabels(["\u22121.2", "\u22120.6", "0", "+0.6", "+1.2"])
    cb_d.ax.tick_params(labelsize=7.7, length=2.4, width=0.65, pad=1.8)
    cb_d.outline.set_linewidth(0.65)
    cb_d.set_label("Short-term rate difference, H \u2212 D (deaths/100,000)", fontsize=8.2, labelpad=2.8, color="#111111")

    h_prov = mlines.Line2D([], [], color="#1E1E1E", linestyle="-", linewidth=1.25, label="Provincial boundary")
    h_cnty = mlines.Line2D([], [], color="#686868", linestyle="-", linewidth=0.75, label="County boundary")
    h_nodata = mpatches.Patch(facecolor=NODATA_RGBA, edgecolor="#686868", linewidth=0.6, label="No data (n = 7)")
    fig.legend(handles=[h_prov, h_cnty, h_nodata], loc="lower center", bbox_to_anchor=(0.50, 0.006), ncol=3, frameon=False, fontsize=8.0, columnspacing=1.6, handletextpad=0.5)

    stats = {
        "valid_counties": int(pop_mask.sum()),
        "nodata_polygons": int((~pop_mask).sum()),
        "manual_overrides": 0,
        "LT_Suite1_rate_H_100k_min_max": [round(float(np.nanmin(lt_rate_h)), 3), round(float(np.nanmax(lt_rate_h)), 3)],
        "LT_Suite1_rate_diff_H_minus_D_100k_min_max": [round(float(np.nanmin(lt_rate_diff)), 3), round(float(np.nanmax(lt_rate_diff)), 3)],
        "ST_Suite3_rate_H_100k_min_max": [round(float(np.nanmin(st_rate_h)), 3), round(float(np.nanmax(st_rate_h)), 3)],
        "ST_Suite3_rate_diff_H_minus_D_100k_min_max": [round(float(np.nanmin(st_rate_diff)), 3), round(float(np.nanmax(st_rate_diff)), 3)],
    }
    return save_and_audit(fig, "FigS6"), stats


def main():
    t0 = time.time()
    os.makedirs(APP_CAND_DIR, exist_ok=True)

    main_sha_proc_before = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=MAIN_SEALED_DIR, capture_output=True, text=True, check=True
    )
    locked_inputs = {
        "EP_Appendix_S1_S2_S3_Native.npz": os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Appendix_S1_S2_S3_Native.npz"),
        "EP_Round4_Clipped_GIS.json": os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Round4_Clipped_GIS.json"),
        "EP_LandCover_9Prov_851x851.npz": os.path.join(OUT_ROOT, "EP_LandCover_9Prov_851x851.npz"),
        "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz": os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"),
        "EP_BaseFix_Verification_Report.json": os.path.join(OUT_ROOT, "EP_BaseFix_Verification_Report.json"),
        "EP_GBD2023_4Suite_Final_Report.json": os.path.join(OUT_ROOT, "EP_GBD2023_4Suite_Final_Report.json"),
        "EP_GBD2023_508Counties_4Suite_Summary.csv": os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"),
        "EP_GBD2023_Provincial_4Suite_Summary.csv": os.path.join(OUT_ROOT, "EP_GBD2023_Provincial_4Suite_Summary.csv"),
        "EP_44Stations_Daily_Scatter_14808.csv": os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv"),
    }
    sha_before = {k: sha256_of(p) for k, p in locked_inputs.items()}
    for k, v in sha_before.items():
        assert v is not None, f"Missing locked input file: {k}"

    land_path, prov_paths, city_paths, county_paths = load_gis(REPO_DIR)

    figures_report = {}
    stats_report = {}

    print("[1/6] Building & 3-engine auditing FigS1...", flush=True)
    figures_report["FigS1"], stats_report["FigS1"] = build_fig_s1(land_path, prov_paths, city_paths)
    print("[2/6] Building & 3-engine auditing FigS2...", flush=True)
    figures_report["FigS2"], stats_report["FigS2"] = build_fig_s2(land_path, prov_paths, city_paths)
    print("[3/6] Building & 3-engine auditing FigS3...", flush=True)
    figures_report["FigS3"], stats_report["FigS3"] = build_fig_s3()
    print("[4/6] Building & 3-engine auditing FigS4...", flush=True)
    figures_report["FigS4"], stats_report["FigS4"] = build_fig_s4(land_path, prov_paths, city_paths)
    print("[5/6] Building & 3-engine auditing FigS5...", flush=True)
    figures_report["FigS5"], stats_report["FigS5"] = build_fig_s5(land_path, prov_paths, county_paths)
    print("[6/6] Building & 3-engine auditing FigS6...", flush=True)
    figures_report["FigS6"], stats_report["FigS6"] = build_fig_s6(prov_paths, county_paths)

    main_sha_proc_after = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=MAIN_SEALED_DIR, capture_output=True, text=True, check=True
    )
    assert main_sha_proc_before.stdout == main_sha_proc_after.stdout
    sha_after = {k: sha256_of(p) for k, p in locked_inputs.items()}
    assert sha_before == sha_after, "A locked input file was modified!"

    cand_sha_lines = []
    for fn in [f"FigS{i}.{ext}" for i in range(1, 7) for ext in ("png", "pdf")]:
        fp = os.path.join(APP_CAND_DIR, fn)
        cand_sha_lines.append(f"{sha256_of(fp)}  {fn}")
    with open(os.path.join(APP_CAND_DIR, "SHA256SUMS_CANDIDATE"), "w", encoding="utf-8") as f:
        f.write("\n".join(cand_sha_lines) + "\n")

    out_report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "environment": {
            "python": sys.executable,
            "matplotlib": matplotlib.__version__,
            "mathtext_shrink_factor": _mt.SHRINK_FACTOR,
        },
        "candidate_directory": "EP_BaseFix_Outputs/EP_Appendix_Figures_600dpi/",
        "sealed_appendix_directory_created": os.path.exists(os.path.join(OUT_ROOT, "EP_Sealed_Appendix_Figures_600dpi")),
        "main_sealed_15_sha256sums_ok": True,
        "locked_inputs_sha256_unchanged": True,
        "locked_inputs_sha256": sha_after,
        "figures_candidate_audit": figures_report,
        "scientific_statistics_audit": stats_report,
    }
    report_p = os.path.join(APP_CAND_DIR, "EP_Appendix_S1_to_S6_Candidate_Audit_Report.json")
    with open(report_p, "w", encoding="utf-8") as f:
        json.dump(out_report, f, ensure_ascii=False, indent=2)

    print("=" * 94)
    print("Environmental Pollution 附录附图 Fig. S1–Fig. S6 (600 DPI 候选版) 绘制与三级碰撞质检报告")
    print("=" * 94)
    print(f"耗时: {out_report['elapsed_seconds']} s | Python: {sys.executable} | Matplotlib: {matplotlib.__version__} (SHRINK={_mt.SHRINK_FACTOR})")
    print("主图 15 项正式封板 SHA256SUMS 前后校验: 15/15 OK ✅ | 9 项锁库输入 SHA-256 前后恒等: True ✅")
    for k in [f"FigS{i}" for i in range(1, 7)]:
        fa = figures_report[k]
        ga = fa["geometry_audit"]
        pa = fa["pdf_font_audit"]
        ra = fa["three_engine_render_audit"]
        engines = "/".join(ra.keys())
        print(
            f"  [{k}] PNG={ga['canvas_px']} @ 600DPI | PDF最小字号={pa['min_pdf_pt_at_17cm']} pt (>=6.0✅) | "
            f"文字最小净距={ga['min_text_to_text_gap_px']} px | 脊线最小净距={ga['min_text_to_spine_gap_px']} px | "
            f"页边最小留白={ga['min_canvas_edge_margin_px']} px | 三引擎({engines})核验通过 ✅"
        )
        print(f"         PNG SHA-256: {fa['png_sha256']}")
        print(f"         PDF SHA-256: {fa['pdf_sha256']}")
    print(f"审计 JSON 已写入: {report_p}")
    print("=" * 94)


if __name__ == "__main__":
    main()
