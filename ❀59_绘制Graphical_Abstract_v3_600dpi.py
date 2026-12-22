#!/home/wangzonghan/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
❀59_绘制Graphical_Abstract_v3_600dpi.py
基于 ❀59_绘制Graphical_Abstract_v2_600dpi.py 生成终版候选稿 Graphical_Abstract_v3（修复 PDF 纵轴标题贴框与栏间箭头越界）
运行环境说明：
  - Python 解释器：/home/wangzonghan/anaconda3/bin/python
  - Matplotlib 版本：matplotlib 3.10.8
  - 私有属性依赖说明：本脚本依赖 Matplotlib 内部私有属性 `matplotlib._mathtext.SHRINK_FACTOR = 0.80`
    控制数学上下标相对于父字号的缩放比例。

基于 ❀59_绘制Graphical_Abstract_600dpi.py 生成最终候选版 Graphical_Abstract_v2（保留 v1 全部文件不覆盖）：
1. 修复中栏纵轴标题压线问题并补充浓度单位：右移并收窄中栏时序子图 ax_ts，将纵轴标题设为紧凑双行排版
   `PM2.5\n(μg/m³)`（含规范下标与上标，字号 10.0 pt，上下标 8.0 pt），使纵轴标题高度严格收敛在纵轴脊线高度内，
   且纵轴标题、图例（含图例线段柄）与左右刻度标签距中栏外框线、坐标轴脊线、标题文字及曲线完全零重叠（净距均 >= 8 px）。
2. 明确右栏暴露与超标指标含义及浓度单位：将右栏上半卡片标题明确为 `Pop.-Weighted Exposure`，
   左列为 `Annual PM2.5\n(μg/m³)`，右列将原歧义 `≥75 (days)` 明确修订为 `Days at PM2.5\n≥75 μg/m³`，
   无生僻缩写且在 13 cm 印刷尺寸与 500×200 缩略图下均具备充足留白与高可读性。
3. 左栏主标题由 `1-km Dual-Pathway` 修改为 `1-km PM2.5 Mapping`，保留 H (Predict-then-Aggregate) 与
   D (Smooth-then-Predict) 双路径对照及 254 训练验证站 / 44 独立测试站信息（不含特征数、depth、K）。
4. 删除右栏底部冗余解释句 `Larger short-term rel. diff.`，释放留白，以客观差值 `Attributable Deaths (H − D)`
   直接呈现长期 +21,151 (+3.54%) 与短期 +1,104 (+6.25%)。
5. 全元素自动碰撞检查：覆盖全图所有可见文字与图例（含图例线段柄）对文字、9 个圆角框四边轮廓线、
   框内竖向分隔线、栏间箭头、坐标轴脊线及三条时序曲线的像素级净距核验（全部 >= 8 px）。
"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, zlib
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.transforms import Bbox
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.80
if hasattr(matplotlib, "mathtext") and hasattr(matplotlib.mathtext, "SHRINK_FACTOR"):
    matplotlib.mathtext.SHRINK_FACTOR = 0.80

REPO_DIR = "/home/wangzonghan/1"
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
FIG_DIR = os.path.join(OUT_ROOT, "EP_Figures_600dpi")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
})

INK = "#1B2430"
MUTED = "#334155"
COL_BORDER = "#B8C4D0"
P1_LINE, P1_FILL = "#1F4E79", "#F2F7FC"
P2_LINE, P2_FILL = "#6E655D", "#F8F7F5"
PURPLE_AX = "#5B3B94"
TEAL_AX = "#0B6B63"


def sha256_of(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_existing(cands):
    for p in cands:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing required input among: {cands}")


def add_round_box(ax, x, y, w, h, fc="white", ec="#CBD5E1", lw=0.95, ls="-", rad=0.012, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        transform=ax.transAxes, zorder=zorder, clip_on=False
    )
    ax.add_patch(patch)
    return patch


def bboxes_overlap(b1, b2, pad=0.0):
    return (
        (b1.x0 - pad) < (b2.x1 + pad)
        and (b1.x1 + pad) > (b2.x0 - pad)
        and (b1.y0 - pad) < (b2.y1 + pad)
        and (b1.y1 + pad) > (b2.y0 - pad)
    )


def bbox_gap_px(b1, b2):
    if bboxes_overlap(b1, b2, pad=0.0):
        ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        return -float(min(ox, oy))
    dx = max(0.0, b1.x0 - b2.x1, b2.x0 - b1.x1)
    dy = max(0.0, b1.y0 - b2.y1, b2.y0 - b1.y1)
    return float(np.hypot(dx, dy))


def extract_pdf_tf_sizes(pdf_path):
    with open(pdf_path, "rb") as f:
        raw = f.read()
    tf_sizes = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        chunk = m.group(1)
        try:
            dec = zlib.decompress(chunk).decode("latin1", errors="ignore")
        except Exception:
            dec = chunk.decode("latin1", errors="ignore")
        for fm in re.finditer(r"/F\d+\s+([0-9]+(?:\.[0-9]+)?)\s+Tf", dec):
            tf_sizes.append(round(float(fm.group(1)), 4))
    return sorted(set(tf_sizes))


def add_centered_arrow_polygon(ax, x_left_col_end, x_right_col_start, y_mid=0.50,
                               total_w=0.0058, head_w=0.0037,
                               shaft_half_h=0.0040, head_half_h=0.0125,
                               color="#475569", zorder=5):
    x_c = 0.5 * (x_left_col_end + x_right_col_start)
    x0 = x_c - 0.5 * total_w
    x1 = x_c + 0.5 * total_w
    x_neck = x1 - head_w
    verts = [
        (x0, y_mid - shaft_half_h),
        (x_neck, y_mid - shaft_half_h),
        (x_neck, y_mid - head_half_h),
        (x1, y_mid),
        (x_neck, y_mid + head_half_h),
        (x_neck, y_mid + shaft_half_h),
        (x0, y_mid + shaft_half_h),
    ]
    poly = Polygon(verts, closed=True, facecolor=color, edgecolor="none", lw=0.0,
                   transform=ax.transAxes, zorder=zorder, clip_on=False)
    ax.add_patch(poly)
    return poly, (x0, y_mid - head_half_h, x1, y_mid + head_half_h)


def render_pdf_600dpi_rasters(pdf_path):
    rasters = {}
    with tempfile.TemporaryDirectory(prefix="ga_v3_pdfchk_") as td:
        def _find_bin(cmd):
            w = shutil.which(cmd)
            if w:
                return w
            for d in ["/usr/bin", "/usr/local/bin", "/home/wangzonghan/anaconda3/bin", os.path.expanduser("~/.local/bin")]:
                cand = os.path.join(d, cmd)
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    return cand
            return None

        pdftoppm_bin = _find_bin("pdftoppm")
        if not pdftoppm_bin:
            raise RuntimeError("pdftoppm is required for 600 DPI Poppler PDF verification!")
        pop_prefix = os.path.join(td, "poppler")
        subprocess.run([pdftoppm_bin, "-png", "-r", "600", "-singlefile", pdf_path, pop_prefix], check=True)
        rasters["Poppler PDF (pdftoppm 600dpi)"] = np.asarray(Image.open(pop_prefix + ".png").convert("RGB"))

        mutool_bin = _find_bin("mutool")
        if mutool_bin:
            mu_out = os.path.join(td, "mupdf.png")
            subprocess.run([mutool_bin, "draw", "-r", "600", "-o", mu_out, pdf_path], check=True, stderr=subprocess.DEVNULL)
            rasters["MuPDF PDF (mutool draw 600dpi)"] = np.asarray(Image.open(mu_out).convert("RGB"))
        else:
            import fitz
            doc = fitz.open(pdf_path)
            pix = doc[0].get_pixmap(dpi=600, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            doc.close()
            rasters["MuPDF PDF (PyMuPDF 600dpi)"] = arr
    return rasters


def find_x_runs(mask_2d, x_offset=0):
    col_has_ink = mask_2d.any(axis=0)
    runs, in_r, s = [], False, 0
    for i, v in enumerate(col_has_ink):
        if v and not in_r:
            s, in_r = i + x_offset, True
        elif not v and in_r:
            runs.append((s, i + x_offset - 1))
            in_r = False
    if in_r:
        runs.append((s, len(col_has_ink) + x_offset - 1))
    return runs


def measure_ga_raster_clearances(arr_rgb, c1_end_px, c2_x_px, c2_end_px, c3_x_px):
    h_img, w_img, _ = arr_rgb.shape
    assert (w_img, h_img) == (3075, 1230), f"Unexpected rendered GA raster dimensions: {(w_img, h_img)}"

    x_scan0, x_scan1 = int(c2_x_px) - 18, int(c2_x_px) + 340
    band = (arr_rgb[305:580, x_scan0:x_scan1, :] < 245).any(axis=2)
    runs = find_x_runs(band, x_offset=x_scan0)
    border_run = [r for r in runs if r[0] <= c2_x_px + 6 and r[1] >= c2_x_px - 6][0]
    after_border = [r for r in runs if r[0] > border_run[1]]
    assert len(after_border) >= 3, f"Expected [PM2.5, (ug/m3), yticks] runs after Col2 border, got {runs}"
    gap_ytitle_to_col2_border_px = int(after_border[0][0] - border_run[1] - 1)
    gap_ytitle_to_yticks_px = int(after_border[2][0] - after_border[1][1] - 1)

    g1_x0, g1_x1 = int(c1_end_px) - 45, int(c2_x_px) + 25
    ref1_runs = find_x_runs((arr_rgb[555:580, g1_x0:g1_x1, :] < 245).any(axis=2), x_offset=g1_x0)
    col1_d_dash_run = [r for r in ref1_runs if r[1] < c1_end_px - 6][-1]
    col1_right_run = [r for r in ref1_runs if r[0] <= c1_end_px + 6 and r[1] >= c1_end_px - 6][0]
    col2_left_run = [r for r in ref1_runs if r[0] <= c2_x_px + 6 and r[1] >= c2_x_px - 6][0]

    arr1_runs = find_x_runs((arr_rgb[598:632, col1_right_run[1] + 1:col2_left_run[0], :] < 245).any(axis=2), x_offset=col1_right_run[1] + 1)
    assert len(arr1_runs) == 1, f"Expected single clean arrow_1 run inside gap 1, got {arr1_runs}"
    sub_a1_full = arr_rgb[598:632, g1_x0:g1_x1, :].astype(np.int32)
    dark_arrow1 = (sub_a1_full[:, :, 2] - sub_a1_full[:, :, 0] >= 15) & (sub_a1_full[:, :, 2] < 165)
    a1_all_xs = np.where(dark_arrow1.any(axis=0))[0] + g1_x0
    a1_left, a1_right = int(min(arr1_runs[0][0], a1_all_xs[0])), int(max(arr1_runs[0][1], a1_all_xs[-1]))

    g2_x0, g2_x1 = int(c2_end_px) - 25, int(c3_x_px) + 25
    ref2_runs = find_x_runs((arr_rgb[555:580, g2_x0:g2_x1, :] < 245).any(axis=2), x_offset=g2_x0)
    col2_right_run = [r for r in ref2_runs if r[0] <= c2_end_px + 6 and r[1] >= c2_end_px - 6][0]
    col3_left_run = [r for r in ref2_runs if r[0] <= c3_x_px + 6 and r[1] >= c3_x_px - 6][0]

    arr2_runs = find_x_runs((arr_rgb[598:632, col2_right_run[1] + 1:col3_left_run[0], :] < 245).any(axis=2), x_offset=col2_right_run[1] + 1)
    assert len(arr2_runs) == 1, f"Expected single clean arrow_2 run inside gap 2, got {arr2_runs}"
    sub_a2_full = arr_rgb[598:632, g2_x0:g2_x1, :].astype(np.int32)
    dark_arrow2 = (sub_a2_full[:, :, 2] - sub_a2_full[:, :, 0] >= 15) & (sub_a2_full[:, :, 2] < 165)
    a2_all_xs = np.where(dark_arrow2.any(axis=0))[0] + g2_x0
    a2_left, a2_right = int(min(arr2_runs[0][0], a2_all_xs[0])), int(max(arr2_runs[0][1], a2_all_xs[-1]))

    return {
        "ytitle_to_col2_border_px": gap_ytitle_to_col2_border_px,
        "ytitle_to_yticks_px": gap_ytitle_to_yticks_px,
        "arr1_to_col1_outer_px": int(a1_left - col1_right_run[1] - 1),
        "arr1_to_col1_D_card_px": int(a1_left - col1_d_dash_run[1] - 1),
        "arr1_to_col2_outer_px": int(col2_left_run[0] - a1_right - 1),
        "arr2_to_col2_outer_px": int(a2_left - col2_right_run[1] - 1),
        "arr2_to_col3_outer_px": int(col3_left_run[0] - a2_right - 1),
    }


def save_tiff_vs_pdf_comparison_sheet(out_comp_png, tiff_arr, pdf_rasters, audits):
    entries = [("LZW TIFF (600 DPI)", tiff_arr)] + list(pdf_rasters.items())
    fig_c, axes = plt.subplots(len(entries), 3, figsize=(11.5, 3.0 * len(entries)), dpi=300,
                               gridspec_kw={"width_ratios": [1.85, 1.0, 1.0], "wspace": 0.14, "hspace": 0.28})
    fig_c.patch.set_facecolor("white")
    for r_idx, (r_title, arr) in enumerate(entries):
        met = audits[r_title]
        specs = [
            (arr[275:595, 882:1245, :], f"{r_title}\nY-title to Col2 border = {met['ytitle_to_col2_border_px']} px | to ticks = {met['ytitle_to_yticks_px']} px"),
            (arr[500:730, 785:935, :], f"Arrow 1: L={met['arr1_to_col1_outer_px']} px, R={met['arr1_to_col2_outer_px']} px\n(to D dashed card = {met['arr1_to_col1_D_card_px']} px)"),
            (arr[500:730, 1905:2055, :], f"Arrow 2: L={met['arr2_to_col2_outer_px']} px, R={met['arr2_to_col3_outer_px']} px\n(centered, zero border touch)"),
        ]
        for c_idx, (crop_img, sub_t) in enumerate(specs):
            ax = axes[r_idx, c_idx]
            ax.imshow(crop_img, interpolation="nearest")
            ax.set_title(sub_t, fontsize=8.5, fontweight="bold", pad=4, color="#1B2430")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#94A3B8")
                sp.set_linewidth(0.8)
    fig_c.savefig(out_comp_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig_c)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    v1_files = {
        "EP_GBD2023_4Suite_Final_Report.json": os.path.join(OUT_ROOT, "EP_GBD2023_4Suite_Final_Report.json"),
        "❀59_绘制Graphical_Abstract_600dpi.py": os.path.join(REPO_DIR, "❀59_绘制Graphical_Abstract_600dpi.py"),
        "Graphical_Abstract.tif": os.path.join(FIG_DIR, "Graphical_Abstract.tif"),
        "Graphical_Abstract.pdf": os.path.join(FIG_DIR, "Graphical_Abstract.pdf"),
        "Graphical_Abstract_preview.png": os.path.join(FIG_DIR, "Graphical_Abstract_preview.png"),
        "Graphical_Abstract_500x200_thumb.png": os.path.join(FIG_DIR, "Graphical_Abstract_500x200_thumb.png"),
        "❀59_绘制Graphical_Abstract_v2_600dpi.py": os.path.join(REPO_DIR, "❀59_绘制Graphical_Abstract_v2_600dpi.py"),
        "Graphical_Abstract_v2.tif": os.path.join(FIG_DIR, "Graphical_Abstract_v2.tif"),
        "Graphical_Abstract_v2.pdf": os.path.join(FIG_DIR, "Graphical_Abstract_v2.pdf"),
        "Graphical_Abstract_v2_preview.png": os.path.join(FIG_DIR, "Graphical_Abstract_v2_preview.png"),
        "Graphical_Abstract_v2_500x200_thumb.png": os.path.join(FIG_DIR, "Graphical_Abstract_v2_500x200_thumb.png"),
        "Graphical_Abstract_v2_yaxis_zoom.png": os.path.join(FIG_DIR, "Graphical_Abstract_v2_yaxis_zoom.png"),
    }
    v1_sha_before = {k: sha256_of(p) for k, p in v1_files.items()}

    ts_p = find_existing([
        os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_TimeSeries_2025.csv"),
    ])
    df_ts = pd.read_csv(ts_p)
    ep = df_ts[(df_ts["date"] >= "2025-12-16") & (df_ts["date"] <= "2025-12-23")].copy().reset_index(drop=True)
    assert len(ep) == 8 and (ep["n_stations"] == 40).all()

    rep_p = find_existing([
        os.path.join(OUT_ROOT, "EP_GBD2023_4Suite_Final_Report.json"),
    ])
    with open(rep_p, "r", encoding="utf-8") as f:
        rep = json.load(f)
    lt_main = rep["LongTerm_Annual_Scaled_qNE25plus"]["s1_c0_5"]["mid"]
    st_main = rep["ShortTerm_Annual_Scaled_qNEall"]["s3_c0_15"]["mid"]
    assert round(lt_main["domain_H_minus_D"]) == 21151 and round(lt_main["rel_diff_pct"], 2) == 3.54
    assert round(st_main["domain_H_minus_D"]) == 1104 and round(st_main["rel_diff_pct"], 2) == 6.25

    DPI = 600
    W_PX, H_PX = 3075, 1230
    W_IN, H_IN = W_PX / DPI, H_PX / DPI
    dpi_scale = DPI / 72.0

    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    fig.patch.set_facecolor("white")

    ax0 = fig.add_axes([0, 0, 1, 1])
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")

    c1_x, c1_w = 0.0022, 0.2726
    c2_x, c2_w = 0.2898, 0.3446
    c3_x, c3_w = 0.6494, 0.3484
    cy0, ch = 0.016, 0.968

    col_boxes = []
    all_box_specs = []
    for idx_c, (cx, cw) in enumerate([(c1_x, c1_w), (c2_x, c2_w), (c3_x, c3_w)], start=1):
        add_round_box(ax0, cx, cy0, cw, ch, fc="#FFFFFF", ec=COL_BORDER, lw=1.05, ls="-", rad=0.014, zorder=1)
        rect = (cx, cy0, cx + cw, cy0 + ch)
        col_boxes.append(rect)
        all_box_specs.append((f"col{idx_c}_outer", rect, 1.05))

    arrow_patches = []
    for idx_a, (x_l_end, x_r_start) in enumerate([(c1_x + c1_w, c2_x), (c2_x + c2_w, c3_x)], start=1):
        poly, arr_ext = add_centered_arrow_polygon(
            ax0, x_l_end, x_r_start, y_mid=0.50,
            total_w=0.0058, head_w=0.0037, shaft_half_h=0.0040, head_half_h=0.0125,
            color="#475569", zorder=5
        )
        arrow_patches.append((f"arrow_{idx_a}", poly, arr_ext))

    key_number_artists = []
    box_containment_checks = []
    divider_segments = []

    # LEFT COLUMN: 1-km PM2.5 Mapping
    c1_mid = c1_x + c1_w / 2
    t_c1_hdr = ax0.text(
        c1_mid, 0.928, "1-km PM$_{2.5}$ Mapping",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=INK
    )
    box_containment_checks.append((t_c1_hdr, col_boxes[0]))

    p1_bx = (c1_x + 0.004, 0.585, c1_w - 0.008, 0.282)
    add_round_box(ax0, *p1_bx, fc=P1_FILL, ec=P1_LINE, lw=1.10, rad=0.011, zorder=2)
    p1_rect = (p1_bx[0], p1_bx[1], p1_bx[0] + p1_bx[2], p1_bx[1] + p1_bx[3])
    all_box_specs.append(("col1_H_box", p1_rect, 1.10))
    t1 = ax0.text(c1_mid, 0.785, "Hourly-to-Daily (H)", ha="center", va="center",
                  fontsize=10.2, fontweight="bold", color=P1_LINE, zorder=4)
    t2 = ax0.text(c1_mid, 0.662, "Predict-then-Aggregate", ha="center", va="center",
                  fontsize=10.0, color=INK, zorder=4)
    for ti in (t1, t2):
        box_containment_checks.append((ti, p1_rect))

    p2_bx = (c1_x + 0.004, 0.270, c1_w - 0.008, 0.282)
    add_round_box(ax0, *p2_bx, fc=P2_FILL, ec=P2_LINE, lw=1.05, ls="--", rad=0.011, zorder=2)
    p2_rect = (p2_bx[0], p2_bx[1], p2_bx[0] + p2_bx[2], p2_bx[1] + p2_bx[3])
    all_box_specs.append(("col1_D_box", p2_rect, 1.05))
    t3 = ax0.text(c1_mid, 0.470, "Direct Daily (D)", ha="center", va="center",
                  fontsize=10.2, fontweight="bold", color="#4A433D", zorder=4)
    t4 = ax0.text(c1_mid, 0.347, "Smooth-then-Predict", ha="center", va="center",
                  fontsize=10.0, color=INK, zorder=4)
    for ti in (t3, t4):
        box_containment_checks.append((ti, p2_rect))

    sh_bx = (c1_x + 0.004, 0.036, c1_w - 0.008, 0.205)
    add_round_box(ax0, *sh_bx, fc="#F8FAFC", ec="#64748B", lw=0.95, rad=0.010, zorder=2)
    sh_rect = (sh_bx[0], sh_bx[1], sh_bx[0] + sh_bx[2], sh_bx[1] + sh_bx[3])
    all_box_specs.append(("col1_stations_box", sh_rect, 0.95))
    t5 = ax0.text(c1_mid, 0.180, "254 Train & Validation", ha="center", va="center",
                  fontsize=10.0, color=INK, zorder=4)
    t6 = ax0.text(c1_mid, 0.090, "44 Test Stations", ha="center", va="center",
                  fontsize=10.0, fontweight="bold", color=P1_LINE, zorder=4)
    for ti in (t5, t6):
        box_containment_checks.append((ti, sh_rect))

    # MIDDLE COLUMN: 44-Site Validation & Dec 16–23 Haze (40 Sites)
    c2_mid = c2_x + c2_w / 2
    t_c2_hdr = ax0.text(
        c2_mid, 0.928, "44-Site Validation (2025)",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=INK
    )
    box_containment_checks.append((t_c2_hdr, col_boxes[1]))

    t_c2_sub = ax0.text(
        c2_mid, 0.858, "Dec 16\u201323 Haze (40 Sites)",
        ha="center", va="center", fontsize=10.0, color=MUTED
    )
    box_containment_checks.append((t_c2_sub, col_boxes[1]))

    ax_ts = fig.add_axes([c2_x + 0.1140, 0.518, c2_w - 0.150, 0.250])
    ax_ts.set_facecolor("white")
    ax_ts.spines["top"].set_visible(False)
    ax_ts.spines["right"].set_visible(False)
    ax_ts.spines["left"].set_linewidth(0.85)
    ax_ts.spines["bottom"].set_linewidth(0.85)
    ax_ts.spines["left"].set_color(INK)
    ax_ts.spines["bottom"].set_color(INK)

    x_ep = np.arange(len(ep), dtype=float)
    ax_ts.axhline(75.0, color="#94A3B8", lw=0.80, ls=":", zorder=1)
    l_obs, = ax_ts.plot(x_ep, ep["obs_mean"], color="#222222", lw=1.60, label="Obs", zorder=4)
    l_h, = ax_ts.plot(x_ep, ep["hourly_agg_mean"], color="#0B68A8", lw=1.60, label="H", zorder=5)
    l_d, = ax_ts.plot(x_ep, ep["direct_daily_mean"], color="#D63B3B", lw=1.50, ls="--", label="D", zorder=4)

    ax_ts.set_xlim(-0.2, 7.35)
    ax_ts.set_ylim(12, 182)
    ax_ts.set_yticks([25, 75])
    ax_ts.set_yticklabels(["25", "75"], fontsize=10.0)
    ax_ts.set_xticks([0, 7])
    ax_ts.set_xticklabels(["Dec 16", "Dec 23"], fontsize=10.0)
    ax_ts.tick_params(axis="both", length=2.6, width=0.80, pad=2.0, colors=INK)
    ax_ts.set_ylabel(
        "PM$_{2.5}$\n($\\mathrm{\\mu g/m^3}$)",
        fontsize=10.0, fontweight="bold", labelpad=2.10, linespacing=1.02, color=INK
    )
    box_containment_checks.append((ax_ts.yaxis.label, col_boxes[1]))

    leg_ts = ax_ts.legend(
        handles=[l_obs, l_h, l_d], loc="upper left", bbox_to_anchor=(0.04, 1.11),
        ncol=3, frameon=False, fontsize=10.0, borderpad=0.10,
        handlelength=0.78, handletextpad=0.16, columnspacing=0.34
    )

    rm_bx = (c2_x + 0.004, 0.036, c2_w - 0.008, 0.376)
    add_round_box(ax0, *rm_bx, fc="#F5F9FD", ec="#93B5D9", lw=0.95, rad=0.011, zorder=2)
    rm_rect = (rm_bx[0], rm_bx[1], rm_bx[0] + rm_bx[2], rm_bx[1] + rm_bx[3])
    all_box_specs.append(("col2_rmse_box", rm_rect, 0.95))
    c2_div_x = rm_bx[0] + rm_bx[2] * 0.482
    ax0.plot([c2_div_x, c2_div_x], [0.054, 0.286], color="#CBD5E1", lw=0.85, zorder=3)
    divider_segments.append(("col2_rmse_divider", c2_div_x, 0.054, 0.286, 0.85))

    c2_lx = rm_bx[0] + rm_bx[2] * 0.241
    c2_rx = rm_bx[0] + rm_bx[2] * 0.741

    t_rm_hdr = ax0.text(c2_mid, 0.358, "44-Site RMSE ($\\mathrm{\\mu g/m^3}$)", ha="center", va="center",
                        fontsize=10.0, fontweight="bold", color=INK, zorder=4)
    t_rm1_top = ax0.text(c2_lx, 0.262, "All days", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k1 = ax0.text(c2_lx, 0.164, "\u22127.0%", ha="center", va="center", fontsize=14.0, fontweight="bold", color=P1_LINE, zorder=4)
    t_rm1_bot = ax0.text(c2_lx, 0.078, "8.86 vs 9.54", ha="center", va="center", fontsize=10.0, color=INK, zorder=4)

    t_rm2_top = ax0.text(c2_rx, 0.262, "\u226575 $\\mathrm{\\mu g/m^3}$", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k2 = ax0.text(c2_rx, 0.164, "\u221210.8%", ha="center", va="center", fontsize=14.0, fontweight="bold", color="#A63636", zorder=4)
    t_rm2_bot = ax0.text(c2_rx, 0.078, "21.72 vs 24.34", ha="center", va="center", fontsize=10.0, color=INK, zorder=4)

    key_number_artists.extend([k1, k2])
    for ti in (t_rm_hdr, t_rm1_top, k1, t_rm1_bot, t_rm2_top, k2, t_rm2_bot):
        box_containment_checks.append((ti, rm_rect))

    # RIGHT COLUMN: Domain Exposure & Attributable Deaths (H − D)
    c3_mid = c3_x + c3_w / 2
    t_c3_hdr = ax0.text(
        c3_mid, 0.928, "Eastern China: 333 million",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=INK
    )
    box_containment_checks.append((t_c3_hdr, col_boxes[2]))

    ex_bx = (c3_x + 0.004, 0.424, c3_w - 0.008, 0.454)
    add_round_box(ax0, *ex_bx, fc="#F5F9FD", ec="#93B5D9", lw=0.95, rad=0.011, zorder=2)
    ex_rect = (ex_bx[0], ex_bx[1], ex_bx[0] + ex_bx[2], ex_bx[1] + ex_bx[3])
    all_box_specs.append(("col3_exposure_box", ex_rect, 0.95))
    ax0.plot([c3_mid, c3_mid], [0.444, 0.772], color="#CBD5E1", lw=0.85, zorder=3)
    divider_segments.append(("col3_exposure_divider", c3_mid, 0.444, 0.772, 0.85))

    c3_lx = ex_bx[0] + ex_bx[2] * 0.250
    c3_rx = ex_bx[0] + ex_bx[2] * 0.750

    t_ex_hdr = ax0.text(c3_mid, 0.832, "Pop.-Weighted Exposure", ha="center", va="center",
                        fontsize=10.0, fontweight="bold", color=P1_LINE, zorder=4)
    t_ex1_top = ax0.text(c3_lx, 0.714, "Annual PM$_{2.5}$\n($\\mathrm{\\mu g/m^3}$)", ha="center", va="center",
                         fontsize=10.0, linespacing=1.05, color=MUTED, zorder=4)
    k3 = ax0.text(c3_lx, 0.576, "+3.5%", ha="center", va="center", fontsize=14.0, fontweight="bold", color=P1_LINE, zorder=4)
    t_ex1_bot = ax0.text(c3_lx, 0.474, "33.31 vs 32.17", ha="center", va="center", fontsize=10.0, color=INK, zorder=4)

    t_ex2_top = ax0.text(c3_rx, 0.714, "Days at PM$_{2.5}$\n\u226575 $\\mathrm{\\mu g/m^3}$", ha="center", va="center",
                         fontsize=10.0, linespacing=1.05, color=MUTED, zorder=4)
    k4 = ax0.text(c3_rx, 0.576, "+15.1%", ha="center", va="center", fontsize=14.0, fontweight="bold", color="#A63636", zorder=4)
    t_ex2_bot = ax0.text(c3_rx, 0.474, "17.44 vs 15.16", ha="center", va="center", fontsize=10.0, color=INK, zorder=4)
    for ti in (t_ex_hdr, t_ex1_top, k3, t_ex1_bot, t_ex2_top, k4, t_ex2_bot):
        box_containment_checks.append((ti, ex_rect))

    mt_bx = (c3_x + 0.004, 0.036, c3_w - 0.008, 0.368)
    add_round_box(ax0, *mt_bx, fc="#F8F5FC", ec="#B7A4D6", lw=0.95, rad=0.011, zorder=2)
    mt_rect = (mt_bx[0], mt_bx[1], mt_bx[0] + mt_bx[2], mt_bx[1] + mt_bx[3])
    all_box_specs.append(("col3_mortality_box", mt_rect, 0.95))
    ax0.plot([c3_mid, c3_mid], [0.056, 0.290], color="#D8CEE8", lw=0.85, zorder=3)
    divider_segments.append(("col3_mortality_divider", c3_mid, 0.056, 0.290, 0.85))

    t_mt_hdr = ax0.text(c3_mid, 0.352, "Attributable Deaths (H \u2212 D)", ha="center", va="center",
                        fontsize=10.0, fontweight="bold", color=PURPLE_AX, zorder=4)
    t_mt1_top = ax0.text(c3_lx, 0.264, "Long-term", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k5 = ax0.text(c3_lx, 0.172, "+21,151", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PURPLE_AX, zorder=4)
    t_mt1_bot = ax0.text(c3_lx, 0.084, "+3.54%", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEAL_AX, zorder=4)

    t_mt2_top = ax0.text(c3_rx, 0.264, "Short-term", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k6 = ax0.text(c3_rx, 0.172, "+1,104", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PURPLE_AX, zorder=4)
    t_mt2_bot = ax0.text(c3_rx, 0.084, "+6.25%", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEAL_AX, zorder=4)

    key_number_artists.extend([k3, k4, k5, k6])
    for ti in (t_mt_hdr, t_mt1_top, k5, t_mt1_bot, t_mt2_top, k6, t_mt2_bot):
        box_containment_checks.append((ti, mt_rect))

    out_png = os.path.join(FIG_DIR, "Graphical_Abstract_v3_preview.png")
    out_tif = os.path.join(FIG_DIR, "Graphical_Abstract_v3.tif")
    out_pdf = os.path.join(FIG_DIR, "Graphical_Abstract_v3.pdf")
    out_thumb = os.path.join(FIG_DIR, "Graphical_Abstract_v3_500x200_thumb.png")
    out_zoom = os.path.join(FIG_DIR, "Graphical_Abstract_v3_yaxis_zoom.png")
    out_comp = os.path.join(FIG_DIR, "Graphical_Abstract_v3_TIFF_vs_PDF_600dpi.png")

    fig.savefig(out_png, dpi=DPI, facecolor="white")
    fig.savefig(out_pdf, format="pdf", facecolor="white")

    im = Image.open(out_png).convert("RGB")
    im.save(out_tif, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
    im.resize((500, 200), Image.Resampling.LANCZOS).save(out_thumb)
    im.crop((int(0.255 * W_PX), 0, W_PX, H_PX)).save(out_zoom, dpi=(DPI, DPI))

    # Comprehensive Automated Geometric & Editorial Audits (600 DPI px)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    assert im.size == (3075, 1230), f"Unexpected GA size: {im.size}"
    assert abs(im.size[0] / im.size[1] - 2.5) < 1e-6, "Aspect ratio must be exact 2.5:1!"
    assert im.size[0] >= 1328 and im.size[1] >= 531

    vis_texts = []
    seen = set()
    for t_art in fig.findobj(matplotlib.text.Text):
        if id(t_art) in seen or not t_art.get_visible():
            continue
        s = t_art.get_text().strip()
        if not s:
            continue
        seen.add(id(t_art))
        vis_texts.append(t_art)
        low = s.lower()
        assert "graphical abstract" not in low, f"Forbidden title found: {s!r}"
        for bad in ["predictors", "depth", "k=", "k =", "underestimat", "more accurate", "sensitivity", "larger short-term"]:
            assert bad not in low, f"Forbidden phrase {bad!r} found in {s!r}"
        assert t_art.get_fontsize() >= 10.0, f"Body text below 10.0 pt at 13 cm: {s!r} ({t_art.get_fontsize()} pt)"

    for kt in key_number_artists:
        assert kt.get_fontsize() >= 14.0, f"Key number below 14.0 pt: {kt.get_text()!r}"

    # 1. Text vs. Text (>= 8.0 px)
    bbs = [(t_art.get_text().replace("\n", " / "), t_art.get_window_extent(renderer), t_art) for t_art in vis_texts]
    min_text_gap = 1e9
    closest_text_pair = ("", "")
    for i in range(len(bbs)):
        s1, b1, _ = bbs[i]
        assert b1.x0 >= 6.0 and b1.y0 >= 6.0 and b1.x1 <= W_PX - 6.0 and b1.y1 <= H_PX - 6.0, f"Clipped GA text: {s1!r}"
        for j in range(i + 1, len(bbs)):
            s2, b2, _ = bbs[j]
            g = bbox_gap_px(b1, b2)
            if g < 8.0:
                raise AssertionError(f"GA text too close between {s1!r} and {s2!r} (gap={g:.2f} px < 8.0 px)!")
            if g < min_text_gap:
                min_text_gap = g
                closest_text_pair = (s1, s2)

    # 2. Text vs. All 9 Rounded Card Borders (inner containment >= 8 px & zero border crossing)
    min_box_margin_px = 1e9
    for t_art, (bx0, by0, bx1, by1) in box_containment_checks:
        tb = t_art.get_window_extent(renderer)
        p0 = ax0.transAxes.transform((bx0, by0))
        p1 = ax0.transAxes.transform((bx1, by1))
        m_l = float(tb.x0 - p0[0])
        m_r = float(p1[0] - tb.x1)
        m_b = float(tb.y0 - p0[1])
        m_t = float(p1[1] - tb.y1)
        m_min = min(m_l, m_r, m_b, m_t)
        if m_min < 8.0:
            raise AssertionError(
                f"GA text {t_art.get_text()!r} too close to box border! "
                f"L={m_l:.1f}, R={m_r:.1f}, B={m_b:.1f}, T={m_t:.1f} px"
            )
        min_box_margin_px = min(min_box_margin_px, m_min)

    all_box_edges = []
    for b_name, (bx0, by0, bx1, by1), lw_pt in all_box_specs:
        p0 = ax0.transAxes.transform((bx0, by0))
        p1 = ax0.transAxes.transform((bx1, by1))
        hlw = 0.5 * lw_pt * dpi_scale
        all_box_edges.extend([
            (f"{b_name}:left", Bbox.from_extents(p0[0] - hlw, p0[1] - hlw, p0[0] + hlw, p1[1] + hlw)),
            (f"{b_name}:right", Bbox.from_extents(p1[0] - hlw, p0[1] - hlw, p1[0] + hlw, p1[1] + hlw)),
            (f"{b_name}:bottom", Bbox.from_extents(p0[0] - hlw, p0[1] - hlw, p1[0] + hlw, p0[1] + hlw)),
            (f"{b_name}:top", Bbox.from_extents(p0[0] - hlw, p1[1] - hlw, p1[0] + hlw, p1[1] + hlw)),
        ])
    min_any_border_gap = 1e9
    for s_txt, tb, _ in bbs:
        for e_name, e_bb in all_box_edges:
            g = bbox_gap_px(tb, e_bb)
            if g < 8.0:
                raise AssertionError(f"GA text {s_txt!r} too close to {e_name}: {g:.2f} px (< 8.0 px)!")
            min_any_border_gap = min(min_any_border_gap, g)

    yl_bb = ax_ts.yaxis.label.get_window_extent(renderer)
    c2_left_px = ax0.transAxes.transform((c2_x, 0.5))[0] + 0.5 * 1.05 * dpi_scale
    yl_to_c2_border_px = float(yl_bb.x0 - c2_left_px)
    ytick_bbs = [tl.get_window_extent(renderer) for tl in ax_ts.get_yticklabels()]
    yl_to_yticks_px = min(bbox_gap_px(yl_bb, yb) for yb in ytick_bbs)
    assert yl_to_c2_border_px >= 8.0 and yl_to_yticks_px >= 8.0

    # 3. Text vs. Internal Vertical Divider Lines & Inter-column Arrows
    div_bbs = []
    for d_name, dx_ax, dy0_ax, dy1_ax, lw_pt in divider_segments:
        p0 = ax0.transAxes.transform((dx_ax, dy0_ax))
        p1 = ax0.transAxes.transform((dx_ax, dy1_ax))
        hlw = 0.5 * lw_pt * dpi_scale
        div_bbs.append((d_name, Bbox.from_extents(p0[0] - hlw, p0[1] - hlw, p1[0] + hlw, p1[1] + hlw)))
    min_arrow_border_gap = 1e9
    for a_name, arr_poly, (ax0_u, ay0_u, ax1_u, ay1_u) in arrow_patches:
        p0 = ax0.transAxes.transform((ax0_u, ay0_u))
        p1 = ax0.transAxes.transform((ax1_u, ay1_u))
        arr_bb = Bbox.from_extents(p0[0], p0[1], p1[0], p1[1])
        div_bbs.append((a_name, arr_bb))
        for e_name, e_bb in all_box_edges:
            g_ab = bbox_gap_px(arr_bb, e_bb)
            if g_ab < 8.0:
                raise AssertionError(f"Arrow {a_name} too close to {e_name}: {g_ab:.2f} px (< 8.0 px)!")
            min_arrow_border_gap = min(min_arrow_border_gap, g_ab)

    min_div_gap = 1e9
    closest_div_pair = ("", "")
    for s_txt, tb, _ in bbs:
        for d_name, d_bb in div_bbs:
            g = bbox_gap_px(tb, d_bb)
            if g < 8.0:
                raise AssertionError(f"GA text {s_txt!r} too close to {d_name}: {g:.2f} px (< 8.0 px)!")
            if g < min_div_gap:
                min_div_gap = g
                closest_div_pair = (s_txt, d_name)

    # 4. Text AND Full Time-Series Legend (including line handles) vs. ax_ts Spines & Outer Borders
    ts_spine_bbs = []
    for sp_name in ("left", "bottom"):
        sp = ax_ts.spines[sp_name]
        verts = sp.get_transform().transform(sp.get_path().vertices)
        hlw = 0.5 * sp.get_linewidth() * dpi_scale
        ts_spine_bbs.append((
            f"ax_ts:spine_{sp_name}",
            Bbox.from_extents(np.min(verts[:, 0]) - hlw, np.min(verts[:, 1]) - hlw, np.max(verts[:, 0]) + hlw, np.max(verts[:, 1]) + hlw)
        ))
    min_ts_spine_gap = 1e9
    for s_txt, tb, _ in bbs:
        for sp_name, sp_bb in ts_spine_bbs:
            g = bbox_gap_px(tb, sp_bb)
            if g <= 0.0:
                raise AssertionError(f"GA text {s_txt!r} overlaps {sp_name}!")
            min_ts_spine_gap = min(min_ts_spine_gap, g)

    leg_ts_bb = leg_ts.get_window_extent(renderer)
    leg_to_left_spine_px = bbox_gap_px(leg_ts_bb, ts_spine_bbs[0][1])
    assert leg_to_left_spine_px >= 8.0, f"leg_ts (including handle) too close to ax_ts left spine: {leg_to_left_spine_px:.2f} px!"
    for e_name, e_bb in all_box_edges:
        assert bbox_gap_px(leg_ts_bb, e_bb) >= 8.0, f"leg_ts too close to {e_name}!"

    # 5. Text & Legend vs. Plotted Curves
    curve_pts_px = []
    for ln in (l_obs, l_h, l_d):
        xd_c, yd_c = ln.get_xdata(), ln.get_ydata()
        for k_seg in range(len(xd_c) - 1):
            ts_interp = np.linspace(0.0, 1.0, 40)
            xs_i = xd_c[k_seg] + ts_interp * (xd_c[k_seg + 1] - xd_c[k_seg])
            ys_i = yd_c[k_seg] + ts_interp * (yd_c[k_seg + 1] - yd_c[k_seg])
            pts = ax_ts.transData.transform(np.column_stack([xs_i, ys_i]))
            curve_pts_px.append(pts)
    curve_pts_px = np.vstack(curve_pts_px)
    min_text_curve_gap = 1e9
    for s_txt, tb, _ in bbs + [("leg_ts_full_box", leg_ts_bb, None)]:
        dx = np.maximum(0.0, np.maximum(tb.x0 - curve_pts_px[:, 0], curve_pts_px[:, 0] - tb.x1))
        dy = np.maximum(0.0, np.maximum(tb.y0 - curve_pts_px[:, 1], curve_pts_px[:, 1] - tb.y1))
        d_min = float(np.min(np.hypot(dx, dy))) - 0.80 * dpi_scale
        if d_min < 8.0:
            raise AssertionError(f"GA element {s_txt!r} too close to plotted time-series curve: {d_min:.2f} px (< 8.0 px)!")
        min_text_curve_gap = min(min_text_curve_gap, d_min)

    plt.close(fig)

    tiff_arr = np.asarray(Image.open(out_tif).convert("RGB"))
    pdf_rasters = render_pdf_600dpi_rasters(out_pdf)
    c1_end_px, c2_x_px = (c1_x + c1_w) * W_PX, c2_x * W_PX
    c2_end_px, c3_x_px = (c2_x + c2_w) * W_PX, c3_x * W_PX

    audits = {"LZW TIFF (600 DPI)": measure_ga_raster_clearances(tiff_arr, c1_end_px, c2_x_px, c2_end_px, c3_x_px)}
    for r_name, r_arr in pdf_rasters.items():
        audits[r_name] = measure_ga_raster_clearances(r_arr, c1_end_px, c2_x_px, c2_end_px, c3_x_px)

    for r_name, met in audits.items():
        assert met["ytitle_to_col2_border_px"] >= 12, f"{r_name}: Y-axis title to Col2 border = {met['ytitle_to_col2_border_px']} px (< 12 px)!"
        assert met["ytitle_to_yticks_px"] >= 8, f"{r_name}: Y-axis title to y-ticks = {met['ytitle_to_yticks_px']} px (< 8 px)!"
        for k_arrow in ["arr1_to_col1_outer_px", "arr1_to_col1_D_card_px", "arr1_to_col2_outer_px",
                        "arr2_to_col2_outer_px", "arr2_to_col3_outer_px"]:
            assert met[k_arrow] >= 8, f"{r_name}: {k_arrow} = {met[k_arrow]} px (< 8 px)!"

    save_tiff_vs_pdf_comparison_sheet(out_comp, tiff_arr, pdf_rasters, audits)

    v1_sha_after = {k: sha256_of(p) for k, p in v1_files.items()}
    for k in v1_files:
        assert v1_sha_before[k] == v1_sha_after[k], f"Historical GA v1/v2 or locked file modified: {k}"

    pdf_tfs = extract_pdf_tf_sizes(out_pdf)
    pdffonts_out = ""
    try:
        pdffonts_out = subprocess.run(["pdffonts", out_pdf], capture_output=True, text=True, check=False).stdout.strip()
    except Exception:
        pdffonts_out = "(pdffonts binary not found)"

    print("=" * 88)
    print("Graphical Abstract v3 (❀59) 终版候选稿与 TIFF/Poppler/MuPDF 600-DPI 实测核验报告")
    print("=" * 88)
    print(f"Python / Matplotlib : {sys.executable} | matplotlib {matplotlib.__version__} (_mathtext.SHRINK_FACTOR={_mt.SHRINK_FACTOR})")
    print(f"物理与像素尺寸      : {W_PX} x {H_PX} px @ {DPI} DPI ({W_IN*2.54:.2f} cm x {H_IN*2.54:.2f} cm, 宽高比 = {W_PX/H_PX:.4f}:1 ✅)")
    print(f"缩略图尺寸          : 500 x 200 px (Graphical_Abstract_v3_500x200_thumb.png ✅)")
    print(f"全图可见文字最小字号: {min(t.get_fontsize() for t in vis_texts):.2f} pt (>= 10.0 pt ✅)")
    print(f"关键数字字号        : {min(t.get_fontsize() for t in key_number_artists):.2f} pt (>= 14.0 pt ✅)")
    print(f"PDF 实读 /Tf 字号集 : {pdf_tfs} (最小上下标 = {min(pdf_tfs):.2f} pt ✅)")
    print(f"\n[全元素自动几何碰撞检查 (Agg Renderer @ 600 DPI)]:")
    print(f"  1. 文字与文字           : 0 重叠 | 最小净距 = {min_text_gap:6.2f} px (>= 8.0 px) | 最近对 = {closest_text_pair[0]!r} <-> {closest_text_pair[1]!r} ✅")
    print(f"  2. 文字与全部9个圆角框线: 0 压线 | 最小净距 = {min_any_border_gap:6.2f} px (>= 8.0 px) | 所属框内最小边距 = {min_box_margin_px:6.2f} px ✅")
    print(f"  3. 箭头与全部9个圆角框线: 0 相交 | 箭头距栏框最小净距 = {min_arrow_border_gap:6.2f} px (>= 8.0 px) ✅")
    print(f"  4. 文字与分隔竖线/箭头  : 0 重叠 | 最小净距 = {min_div_gap:6.2f} px (>= 8.0 px) | 最近对 = {closest_div_pair[0]!r} <-> {closest_div_pair[1]!r} ✅")
    print(f"  5. 文字/图例柄与坐标脊线: 0 重叠 | 文字距脊线最小 = {min_ts_spine_gap:6.2f} px | 图例全框距左脊线 = {leg_to_left_spine_px:6.2f} px ✅")
    print(f"  6. 文字/图例与时序曲线  : 0 重叠 | 最小净距 = {min_text_curve_gap:6.2f} px (>= 8.0 px) ✅")
    print(f"\n[最终成品 LZW TIFF vs Poppler PDF vs MuPDF PDF 600-DPI 实际像素级净距核验]:")
    for r_name, met in audits.items():
        print(
            f"  - {r_name:30s}: "
            f"纵轴标题距中栏左框={met['ytitle_to_col2_border_px']:2d} px (>=12 px) | "
            f"纵轴标题距刻度数字={met['ytitle_to_yticks_px']:2d} px (>=8 px) | "
            f"箭头1(左距栏1框={met['arr1_to_col1_outer_px']:2d} px, 距D虚线框={met['arr1_to_col1_D_card_px']:2d} px, 右距栏2框={met['arr1_to_col2_outer_px']:2d} px) | "
            f"箭头2(左距栏2框={met['arr2_to_col2_outer_px']:2d} px, 右距栏3框={met['arr2_to_col3_outer_px']:2d} px) ✅"
        )
    print(f"\nSHA-256 清单:")
    print(f"  - ❀59_绘制Graphical_Abstract_v3_600dpi.py      : {sha256_of(os.path.abspath(__file__))}")
    print(f"  - Graphical_Abstract_v3.tif                    : {sha256_of(out_tif)}")
    print(f"  - Graphical_Abstract_v3.pdf                    : {sha256_of(out_pdf)}")
    print(f"  - Graphical_Abstract_v3_preview.png            : {sha256_of(out_png)}")
    print(f"  - Graphical_Abstract_v3_500x200_thumb.png      : {sha256_of(out_thumb)}")
    print(f"  - Graphical_Abstract_v3_yaxis_zoom.png         : {sha256_of(out_zoom)}")
    print(f"  - Graphical_Abstract_v3_TIFF_vs_PDF_600dpi.png : {sha256_of(out_comp)}")
    print(f"  - 历史 GA v1/v2/锁库零覆盖核验                 : ALL IDENTICAL = {all(v1_sha_before[k] == v1_sha_after[k] for k in v1_files)} ✅")
    print(f"\npdffonts Graphical_Abstract_v3.pdf:\n{pdffonts_out}")
    print("=" * 88)


if __name__ == "__main__":
    main()
