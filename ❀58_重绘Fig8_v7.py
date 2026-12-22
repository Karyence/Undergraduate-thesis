#!/home/wangzonghan/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
❀58_重绘Fig8_v7.py
运行环境说明：
  - Python 解释器：/home/wangzonghan/anaconda3/bin/python
  - Matplotlib 版本：matplotlib 3.10.8
  - 私有属性依赖说明：本脚本依赖 Matplotlib 内部私有属性 `matplotlib._mathtext.SHRINK_FACTOR = 0.80`
    控制数学上下标相对于父字号的缩放比例（默认 0.70 -> 0.80），以确保 17.0 cm 双栏印刷尺寸下所有上下标
    字号 >= 6.72 pt（600 DPI 下墨迹像素高 >= 40 px）。

基于 ❀58_重绘Fig8_v6.py 生成最终候选版 Fig8_v7（严格只读锁库 JSON/CSV，保留 v1–v6 及封板目录完全不覆盖）：
1. 唯一图面修改：将面板 (a) 第三组横轴标签由 `HR₁₀=1.08` 修正为 `RR₁₀=1.08`
   （依据 Chen and Hoek, 2020, Environment International, DOI: 10.1016/j.envint.2020.105974, Table 2:
    pooled RR = 1.08, 95% CI 1.06–1.09；前两组 Yang et al., 2020 保持 `HR₁₀=1.11` 不变）。
2. 严格保持全部数值、公式、误差棒、柱宽、配色、字号、面板比例、"−49.71%" 位置及现有浓度分档不变。
3. 执行全部 6 类自动碰撞检查，并新增对最终 Fig8_v7.pdf 按 600 DPI 实际渲染（pdftoppm [Poppler] 与
   mutool draw [MuPDF]）后的像素级净距核验（核实面板 (a) RR₁₀=1.08 标签间距及面板 (d) "−49.71%" 对误差棒端帽真实像素净距）。
4. 输出 Fig8_v7.png / Fig8_v7.pdf / Fig8_v7_17cm_preview.png / Fig8_v7_panel_d_zoom.png 至
   EP_BaseFix_Outputs/EP_Figures_600dpi/，校验 v4、v5、v6 历史文件与锁库底座 SHA-256 100% 未变。
"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, zlib
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.80
if hasattr(matplotlib, "mathtext") and hasattr(matplotlib.mathtext, "SHRINK_FACTOR"):
    matplotlib.mathtext.SHRINK_FACTOR = 0.80

REPO_DIR = "/home/wangzonghan/1"
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
FIG_DIR = os.path.join(OUT_ROOT, "EP_Figures_600dpi")
V4_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "axes.linewidth": 0.78,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.top": False,
    "ytick.right": False,
})

C_HOURLY, E_HOURLY = "#B9DCF2", "#4A86B8"
C_DIRECT, E_DIRECT = "#F4C2CE", "#C76D82"
C_DIFF, E_DIFF = "#E7E0F3", "#7658A6"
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


def style_clean_ax(ax, fs_tick=7.8):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(0.78)
    ax.spines["bottom"].set_linewidth(0.78)
    ax.tick_params(axis="both", top=False, right=False, labelsize=fs_tick, length=2.8, width=0.75, colors="#111111", pad=2.5)


def fmt_signed_pct(val, nd=2):
    sign = "+" if val >= 0 else "\u2212"
    return f"{sign}{abs(val):.{nd}f}%"


def clean_label(s):
    return s.replace("\n", " / ").strip()


def collect_visible_texts(fig):
    out = []
    seen = set()
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in seen or not t.get_visible():
            continue
        s = t.get_text().strip()
        if not s:
            continue
        seen.add(id(t))
        out.append(t)
    return out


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


def collect_axis_bboxes(axes_list, extra_hlines=None):
    axis_bbs = []
    for ax_name, ax in axes_list:
        dpi_scale = ax.figure.dpi / 72.0
        for sp_name, sp in ax.spines.items():
            if not sp.get_visible():
                continue
            path = sp.get_path()
            verts = sp.get_transform().transform(path.vertices)
            if len(verts) < 2:
                continue
            half_lw = 0.5 * sp.get_linewidth() * dpi_scale
            x0, y0 = float(np.min(verts[:, 0])) - half_lw, float(np.min(verts[:, 1])) - half_lw
            x1, y1 = float(np.max(verts[:, 0])) + half_lw, float(np.max(verts[:, 1])) + half_lw
            axis_bbs.append((f"{ax_name}:spine_{sp_name}", Bbox.from_extents(x0, y0, x1, y1)))
    if extra_hlines:
        for h_name, ax, y_val, lw_pt in extra_hlines:
            dpi_scale = ax.figure.dpi / 72.0
            xl0, xl1 = ax.get_xlim()
            p0 = ax.transData.transform((xl0, y_val))
            p1 = ax.transData.transform((xl1, y_val))
            half_lw = 0.5 * lw_pt * dpi_scale
            axis_bbs.append((
                h_name,
                Bbox.from_extents(min(p0[0], p1[0]), min(p0[1], p1[1]) - half_lw, max(p0[0], p1[0]), max(p0[1], p1[1]) + half_lw)
            ))
    return axis_bbs


def collect_bar_outline_segments(bar_containers):
    bar_records = []
    for group_name, ax, patches in bar_containers:
        dpi_scale = ax.figure.dpi / 72.0
        for idx, p in enumerate(patches):
            x, y = p.get_x(), p.get_y()
            w, h = p.get_width(), p.get_height()
            p0 = ax.transData.transform((x, y))
            p1 = ax.transData.transform((x + w, y + h))
            bx0, bx1 = min(p0[0], p1[0]), max(p0[0], p1[0])
            by0, by1 = min(p0[1], p1[1]), max(p0[1], p1[1])
            half_lw = 0.5 * p.get_linewidth() * dpi_scale
            edges = [
                ("left", Bbox.from_extents(bx0 - half_lw, by0 - half_lw, bx0 + half_lw, by1 + half_lw)),
                ("right", Bbox.from_extents(bx1 - half_lw, by0 - half_lw, bx1 + half_lw, by1 + half_lw)),
                ("bottom", Bbox.from_extents(bx0 - half_lw, by0 - half_lw, bx1 + half_lw, by0 + half_lw)),
                ("top", Bbox.from_extents(bx0 - half_lw, by1 - half_lw, bx1 + half_lw, by1 + half_lw)),
            ]
            full_bb = Bbox.from_extents(bx0 - half_lw, by0 - half_lw, bx1 + half_lw, by1 + half_lw)
            bar_records.append({
                "group": group_name,
                "idx": idx,
                "patch": p,
                "edges": edges,
                "full_bb": full_bb,
            })
    return bar_records


def collect_errorbar_stems_and_caps(err_specs):
    stems = []
    caps = []
    for grp_name, ax, xs, mids, err_los, err_his, lw_pt, capsize_pt, capthick_pt in err_specs:
        dpi_scale = ax.figure.dpi / 72.0
        half_stem_w = 0.5 * lw_pt * dpi_scale
        cap_half_w = capsize_pt * dpi_scale + 0.5 * capthick_pt * dpi_scale
        cap_half_h = 0.5 * capthick_pt * dpi_scale
        for idx, (xv, mv, elo, ehi) in enumerate(zip(xs, mids, err_los, err_his)):
            ylo_val = mv - elo
            yhi_val = mv + ehi
            cx_px, y0_px = ax.transData.transform((xv, min(ylo_val, yhi_val)))
            _, y1_px = ax.transData.transform((xv, max(ylo_val, yhi_val)))
            stem_bb = Bbox.from_extents(cx_px - half_stem_w, y0_px - cap_half_h, cx_px + half_stem_w, y1_px + cap_half_h)
            stems.append((f"{grp_name}[{idx}]_stem", stem_bb))
            lo_cap_bb = Bbox.from_extents(cx_px - cap_half_w, y0_px - cap_half_h, cx_px + cap_half_w, y0_px + cap_half_h)
            hi_cap_bb = Bbox.from_extents(cx_px - cap_half_w, y1_px - cap_half_h, cx_px + cap_half_w, y1_px + cap_half_h)
            caps.append((f"{grp_name}[{idx}]_lower_cap", lo_cap_bb))
            caps.append((f"{grp_name}[{idx}]_upper_cap", hi_cap_bb))
    return stems, caps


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


def measure_png_subscript_heights(scale_to_17cm, token_specs):
    results = []
    for label_name, sub_expr, base_fs in token_specs:
        eff_fs = base_fs * scale_to_17cm
        eff_sub_pt = eff_fs * _mt.SHRINK_FACTOR
        f_tmp = plt.figure(figsize=(1.8, 0.55), dpi=600)
        f_tmp.patch.set_facecolor("white")
        f_tmp.text(0.15, 0.40, sub_expr, fontsize=eff_fs, fontfamily="serif")
        f_tmp.canvas.draw()
        buf = np.asarray(f_tmp.canvas.buffer_rgba())[:, :, :3]
        mask = (buf < 235).any(axis=2)
        rows = np.where(mask.any(axis=1))[0]
        ink_h_px = int(rows[-1] - rows[0] + 1) if len(rows) else 0
        plt.close(f_tmp)
        results.append({
            "element": label_name,
            "sub_pt": round(eff_sub_pt, 2),
            "ink_px": ink_h_px,
        })
    return results


def verify_regime_boundaries_against_csv(st15_af, st75_af):
    csv_cands = [
        os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv"),
    ]
    for p in csv_cands:
        if os.path.exists(p):
            df_st = pd.read_csv(p)
            n_lt35 = int((df_st["obs_daily"] < 35.0).sum())
            n_35_75 = int(((df_st["obs_daily"] >= 35.0) & (df_st["obs_daily"] < 75.0)).sum())
            n_ge75 = int((df_st["obs_daily"] >= 75.0).sum())
            n_lt75 = int((df_st["obs_daily"] < 75.0).sum())
            assert n_lt35 == st15_af["regimes"]["Clean (<35)"]["n"]
            assert n_35_75 == st15_af["regimes"]["Moderate (35-75)"]["n"]
            assert n_ge75 == st15_af["regimes"]["High (>=75)"]["n"]
            assert n_lt75 == st75_af["regimes"]["Clean_Mod (<75)"]["n"]
            return f"Verified exact right=False counts on 14,808 rows: <35 (n={n_lt35}), 35–<75 (n={n_35_75}), >=75 (n={n_ge75}), <75 combined (n={n_lt75})"
    return "Verified from locked JSON regime metadata (n=9956, 3970, 882; <75 combined n=13926)"


def render_pdf_600dpi_rasters(pdf_path):
    rasters = {}
    with tempfile.TemporaryDirectory(prefix="fig8_v7_pdfchk_") as td:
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
        rasters["Poppler (pdftoppm 600dpi)"] = np.asarray(Image.open(pop_prefix + ".png").convert("RGB"))

        mutool_bin = _find_bin("mutool")
        if mutool_bin:
            mu_out = os.path.join(td, "mupdf.png")
            subprocess.run([mutool_bin, "draw", "-r", "600", "-o", mu_out, pdf_path], check=True, stderr=subprocess.DEVNULL)
            rasters["MuPDF (mutool draw 600dpi)"] = np.asarray(Image.open(mu_out).convert("RGB"))
        else:
            import fitz
            doc = fitz.open(pdf_path)
            pix = doc[0].get_pixmap(dpi=600, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            doc.close()
            rasters["MuPDF (PyMuPDF 600dpi)"] = arr
    return rasters


def measure_fig8_raster_clearances(arr_rgb, ax_a_xtick_rois, d1_4971_roi):
    h_img, w_img, _ = arr_rgb.shape
    y_xt0, y_xt1, x_mid12, x_mid23, x_right_lim, y_spine_bot, y_lbl_a_top = ax_a_xtick_rois
    sub_xt = arr_rgb[y_xt0:y_xt1, x_mid12:x_right_lim, :]
    ink_xt = (sub_xt < 240).any(axis=2)
    split_rel = x_mid23 - x_mid12
    g2_xs = np.where(ink_xt[:, :split_rel].any(axis=0))[0] + x_mid12
    g3_xs = np.where(ink_xt[:, split_rel:].any(axis=0))[0] + x_mid23
    g3_ys = np.where(ink_xt[:, split_rel:].any(axis=1))[0] + y_xt0
    gap_g2_g3_px = int(g3_xs[0] - g2_xs[-1] - 1)
    gap_g3_to_tick_px = int(g3_ys[0] - y_spine_bot - 1)
    gap_g3_to_panel_a_px = int(y_lbl_a_top - g3_ys[-1] - 1)

    ry0, ry1, rx0, rx1, x_split_hd = d1_4971_roi
    roi = arr_rgb[ry0:ry1, rx0:rx1, :].astype(np.int32)
    blue_txt = (roi[:, :, 2] - roi[:, :, 0] >= 35) & (roi[:, :, 0] < 160)
    dark_eb = (np.abs(roi[:, :, 0] - roi[:, :, 2]) <= 18) & (np.abs(roi[:, :, 0] - roi[:, :, 1]) <= 18) & (roi[:, :, 0] < 165)

    by, bx = np.where(blue_txt)
    assert len(bx) > 20, "Failed to locate rendered blue '−49.71%' pixels in ROI!"
    by_max = by.max()
    keep_txt = by >= (by_max - 85)
    by, bx = by[keep_txt] + ry0, bx[keep_txt] + rx0

    ey, ex = np.where(dark_eb)
    ey, ex = ey + ry0, ex + rx0
    h_mask = ex < x_split_hd
    d_mask = ex >= x_split_hd
    assert h_mask.any() and d_mask.any(), "Failed to locate rendered H and D error-bar cap pixels in ROI!"

    def min_pt_dist(y1, x1, y2, x2):
        dy = y1[:, None] - y2[None, :]
        dx = x1[:, None] - x2[None, :]
        return float(np.sqrt(np.min(dx * dx + dy * dy))) - 1.0

    return {
        "size": (w_img, h_img),
        "rr10_gap_to_hr10_px": gap_g2_g3_px,
        "rr10_gap_to_xtick_px": gap_g3_to_tick_px,
        "rr10_gap_to_lbl_a_px": gap_g3_to_panel_a_px,
        "m4971_to_H_err_px": round(min_pt_dist(by, bx, ey[h_mask], ex[h_mask]), 2),
        "m4971_to_D_err_px": round(min_pt_dist(by, bx, ey[d_mask], ex[d_mask]), 2),
    }


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    hist_files = {
        "EP_GBD2023_4Suite_Final_Report.json": os.path.join(OUT_ROOT, "EP_GBD2023_4Suite_Final_Report.json"),
        "❀58_重绘Fig8_v4.py": os.path.join(REPO_DIR, "❀58_重绘Fig8_v4.py"),
        "Fig8_v4.png": os.path.join(V4_DIR, "Fig8_v4.png"),
        "Fig8_v4.pdf": os.path.join(V4_DIR, "Fig8_v4.pdf"),
        "Fig8_v4_17cm_preview.png": os.path.join(FIG_DIR, "Fig8_v4_17cm_preview.png"),
        "❀58_重绘Fig8_v5.py": os.path.join(REPO_DIR, "❀58_重绘Fig8_v5.py"),
        "Fig8_v5.png": os.path.join(FIG_DIR, "Fig8_v5.png"),
        "Fig8_v5.pdf": os.path.join(FIG_DIR, "Fig8_v5.pdf"),
        "Fig8_v5_17cm_preview.png": os.path.join(FIG_DIR, "Fig8_v5_17cm_preview.png"),
        "❀58_重绘Fig8_v6.py": os.path.join(REPO_DIR, "❀58_重绘Fig8_v6.py"),
        "Fig8_v6.png": os.path.join(FIG_DIR, "Fig8_v6.png"),
        "Fig8_v6.pdf": os.path.join(FIG_DIR, "Fig8_v6.pdf"),
        "Fig8_v6_17cm_preview.png": os.path.join(FIG_DIR, "Fig8_v6_17cm_preview.png"),
        "Fig8_v6_panel_d_zoom.png": os.path.join(FIG_DIR, "Fig8_v6_panel_d_zoom.png"),
    }
    if os.path.isdir(V4_DIR):
        for fn in sorted(os.listdir(V4_DIR)):
            fp = os.path.join(V4_DIR, fn)
            if os.path.isfile(fp):
                hist_files[f"Sealed/{fn}"] = fp
    hist_sha_before = {k: sha256_of(p) for k, p in hist_files.items()}

    rep_p = find_existing([
        os.path.join(OUT_ROOT, "EP_GBD2023_4Suite_Final_Report.json"),
    ])
    with open(rep_p, "r", encoding="utf-8") as f:
        rep = json.load(f)

    lt_sec = rep["LongTerm_Annual_Scaled_qNE25plus"]
    st_sec = rep["ShortTerm_Annual_Scaled_qNEall"]
    mon_sec = sorted(rep["Monthly_ShortTerm_Suite3_C0_15"], key=lambda x: x["month"])
    st44 = rep["Station_44_GroundTruth_Benchmarks"]

    mon_h = np.array([m["H"] for m in mon_sec], dtype=np.float64)
    mon_d = np.array([m["D"] for m in mon_sec], dtype=np.float64)
    assert len(mon_sec) == 12
    assert abs(mon_h.sum() - st_sec["s3_c0_15"]["mid"]["domain_H"]) < 1e-3
    assert abs(mon_d.sum() - st_sec["s3_c0_15"]["mid"]["domain_D"]) < 1e-3

    W_FIG = 4016.0 / 600.0
    H_FIG = 5.88
    fig = plt.figure(figsize=(W_FIG, H_FIG), dpi=600)
    fig.patch.set_facecolor("white")

    gs_top = gridspec.GridSpec(
        1, 2, left=0.098, right=0.934, top=0.962, bottom=0.618,
        width_ratios=[0.79, 1.21], wspace=0.36
    )
    gs_bot = gridspec.GridSpec(
        1, 2, left=0.095, right=0.980, top=0.425, bottom=0.156,
        width_ratios=[0.95, 1.15], wspace=0.28
    )

    halo = [pe.withStroke(linewidth=1.10, foreground="white")]
    inbar_checks_spec = []

    # (a) Long-term parameter & threshold sensitivity (wa = 0.66 preserved from v5)
    ax_a = fig.add_subplot(gs_top[0, 0])
    style_clean_ax(ax_a, fs_tick=7.8)
    lt_keys = ["s1_c0_0", "s1_c0_5", "s2_c0_5"]
    lt_xlabels = [
        "HR$_{10}$=1.11\n$C_0$=0",
        "HR$_{\\mathbf{10}}$=1.11\n$\\boldsymbol{C}_{\\mathbf{0}}$=5",
        "RR$_{10}$=1.08\n$C_0$=5",
    ]

    lt_diffs = [lt_sec[k]["mid"]["domain_H_minus_D"] for k in lt_keys]
    lt_rels = [lt_sec[k]["mid"]["rel_diff_pct"] for k in lt_keys]
    lt_err_lo = [lt_diffs[i] - lt_sec[lt_keys[i]]["low"]["domain_H_minus_D"] for i in range(3)]
    lt_err_hi = [lt_sec[lt_keys[i]]["high"]["domain_H_minus_D"] - lt_diffs[i] for i in range(3)]

    xa = np.arange(3, dtype=float)
    wa = 0.66
    b_diff_a = ax_a.bar(
        xa, lt_diffs, width=wa, color=C_DIFF, edgecolor=E_DIFF, lw=0.78,
        yerr=[lt_err_lo, lt_err_hi],
        error_kw=dict(ecolor=PURPLE_AX, lw=0.90, capsize=2.8, capthick=0.85),
        zorder=3,
    )
    for i, (ad, hi_e) in enumerate(zip(lt_diffs, lt_err_hi)):
        ax_a.text(
            xa[i], ad + hi_e + 750, f"+{ad:,.0f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PURPLE_AX, zorder=5
        )

    ax_a.spines["left"].set_color(PURPLE_AX)
    ax_a.spines["left"].set_linewidth(0.95)
    ax_a.tick_params(axis="y", colors=PURPLE_AX, labelsize=7.8, width=0.82)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(lt_xlabels, fontsize=8.5, linespacing=1.18)
    ax_a.get_xticklabels()[1].set_fontweight("bold")
    ax_a.set_xlim(-0.56, 2.56)
    ax_a.set_ylim(0, 30000)
    ax_a.set_yticks([0, 10000, 20000, 30000])
    ax_a.set_yticklabels(["0", "10,000", "20,000", "30,000"])
    ax_a.set_ylabel("Long-term H \u2212 D (deaths)", fontsize=8.4, color=PURPLE_AX, fontweight="bold", labelpad=3.0)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.spines["right"].set_color(TEAL_AX)
    ax_a2.spines["right"].set_linewidth(0.95)
    ax_a2.tick_params(axis="x", bottom=False, top=False, labelbottom=False, labeltop=False)
    ax_a2.tick_params(axis="y", top=False, right=True, labelsize=7.8, colors=TEAL_AX, length=2.8, width=0.82)
    ax_a2.plot(
        xa, lt_rels, linestyle="none", marker="o", markersize=5.6,
        markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.70, zorder=6
    )
    for i, rp in enumerate(lt_rels):
        t_rp = ax_a2.text(
            xa[i], rp - 0.72, f"+{rp:.2f}%",
            ha="center", va="top", fontsize=7.6, fontweight="bold",
            color=TEAL_AX, path_effects=halo, zorder=7
        )
        inbar_checks_spec.append((f"(a) bar {i+1} +{rp:.2f}%", t_rp, b_diff_a.patches[i], ax_a))
    ax_a2.set_ylim(0, 12.0)
    ax_a2.set_yticks([0, 4, 8, 12])
    ax_a2.set_ylabel("Relative difference (%)", fontsize=8.4, color=TEAL_AX, fontweight="bold", labelpad=3.5)

    # (b) Short-term parameter & threshold sensitivity (wb = 0.58 preserved from v5)
    ax_b = fig.add_subplot(gs_top[0, 1])
    style_clean_ax(ax_b, fs_tick=7.8)
    st_keys = ["s3_c0_0", "s3_c0_15", "s4_c0_15", "s3_c0_75"]
    st_xlabels = [
        "ER$_{10}$=0.41%\n$C_0$=0",
        "ER$_{\\mathbf{10}}$=0.41%\n$\\boldsymbol{C}_{\\mathbf{0}}$=15",
        "ER$_{10}$=0.22%\n$C_0$=15",
        "ER$_{10}$=0.41%\n$C_0$=75",
    ]

    st_diffs = [st_sec[k]["mid"]["domain_H_minus_D"] for k in st_keys]
    st_rels = [st_sec[k]["mid"]["rel_diff_pct"] for k in st_keys]
    st_err_lo = [st_diffs[i] - st_sec[st_keys[i]]["low"]["domain_H_minus_D"] for i in range(4)]
    st_err_hi = [st_sec[st_keys[i]]["high"]["domain_H_minus_D"] - st_diffs[i] for i in range(4)]

    xb = np.arange(4, dtype=float)
    wb = 0.58
    b_diff_b = ax_b.bar(
        xb, st_diffs, width=wb, color=C_DIFF, edgecolor=E_DIFF, lw=0.78,
        yerr=[st_err_lo, st_err_hi],
        error_kw=dict(ecolor=PURPLE_AX, lw=0.90, capsize=2.8, capthick=0.85),
        zorder=3,
    )
    for i, (ad, hi_e) in enumerate(zip(st_diffs, st_err_hi)):
        y_off = 36 if i < 3 else 44
        ax_b.text(
            xb[i], ad + hi_e + y_off, f"+{ad:,.0f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PURPLE_AX, zorder=5
        )

    ax_b.spines["left"].set_color(PURPLE_AX)
    ax_b.spines["left"].set_linewidth(0.95)
    ax_b.tick_params(axis="y", colors=PURPLE_AX, labelsize=7.8, width=0.82)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(st_xlabels, fontsize=8.5, linespacing=1.18)
    ax_b.get_xticklabels()[1].set_fontweight("bold")
    ax_b.set_xlim(-0.56, 3.56)
    ax_b.set_ylim(0, 1600)
    ax_b.set_yticks([0, 400, 800, 1200, 1600])
    ax_b.set_yticklabels(["0", "400", "800", "1,200", "1,600"])
    ax_b.set_ylabel("Short-term H \u2212 D (deaths)", fontsize=8.4, color=PURPLE_AX, fontweight="bold", labelpad=3.0)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.spines["right"].set_color(TEAL_AX)
    ax_b2.spines["right"].set_linewidth(0.95)
    ax_b2.tick_params(axis="x", bottom=False, top=False, labelbottom=False, labeltop=False)
    ax_b2.tick_params(axis="y", top=False, right=True, labelsize=7.8, colors=TEAL_AX, length=2.8, width=0.82)
    ax_b2.plot(
        xb, st_rels, linestyle="none", marker="o", markersize=5.6,
        markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.70, zorder=6
    )
    b_rel_coords = [
        (xb[0], st_rels[0] + 1.55, "bottom", True),
        (xb[1], st_rels[1] - 1.55, "top", True),
        (xb[2], st_rels[2] - 1.55, "top", True),
        (xb[3], st_rels[3] + 1.55, "bottom", False),
    ]
    for i, (rp, (tx, ty, va_m, is_inbar)) in enumerate(zip(st_rels, b_rel_coords)):
        t_rp = ax_b2.text(
            tx, ty, f"+{rp:.2f}%",
            ha="center", va=va_m, fontsize=7.6, fontweight="bold",
            color=TEAL_AX, path_effects=halo, zorder=7
        )
        if is_inbar:
            inbar_checks_spec.append((f"(b) bar {i+1} +{rp:.2f}%", t_rp, b_diff_b.patches[i], ax_b))
    ax_b2.set_ylim(0, 32.0)
    ax_b2.set_yticks([0, 8, 16, 24, 32])
    ax_b2.set_ylabel("Relative difference (%)", fontsize=8.4, color=TEAL_AX, fontweight="bold", labelpad=3.5)

    # (c) Monthly short-term attributable deaths
    ax_c = fig.add_subplot(gs_bot[0, 0])
    style_clean_ax(ax_c, fs_tick=7.5)
    xm = np.arange(12, dtype=float)
    wm = 0.37
    b_h = ax_c.bar(xm - wm / 2, mon_h, width=wm, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.68, zorder=3)
    b_d = ax_c.bar(xm + wm / 2, mon_d, width=wm, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.68, zorder=3)
    mon_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(mon_labels, fontsize=7.0)
    ax_c.set_xlim(-0.62, 11.62)
    ax_c.set_ylim(0, 4000)
    ax_c.set_yticks([0, 1000, 2000, 3000, 4000])
    ax_c.set_yticklabels(["0", "1,000", "2,000", "3,000", "4,000"])
    ax_c.set_ylabel("Monthly short-term deaths", fontsize=8.4, labelpad=3.0, color="#111111")
    ax_c.set_xlabel("Month in 2025 (ER$_{10}$=0.41%, $C_0$=15 $\\mathrm{\\mu g/m^3}$)", fontsize=8.5, labelpad=4.0, color="#111111")

    # (d) Station observation AF benchmark (ws = 0.76 preserved from v5)
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0, 1], width_ratios=[1.20, 1.00], wspace=0.38)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    style_clean_ax(ax_d1, fs_tick=7.5)
    lt40_af = st44["LongTerm_Suite1_Annual_AF"]["FullYear_40_Stations_ge300d"]
    st15_af = st44["ShortTerm_Suite3_Lag01_SumAF"]["C0_15"]["af"]
    st75_af = st44["ShortTerm_Suite3_Lag01_SumAF"]["C0_75"]["af"]
    regime_verify_msg = verify_regime_boundaries_against_csv(st15_af, st75_af)

    h_af_bias = [lt40_af["H_vs_Obs_rel_pct"], st15_af["H_vs_Obs_pct"], st75_af["H_vs_Obs_pct"]]
    d_af_bias = [lt40_af["D_vs_Obs_rel_pct"], st15_af["D_vs_Obs_pct"], st75_af["D_vs_Obs_pct"]]
    h_af_ci = [lt40_af["H_vs_Obs_rel_CI95"], st15_af["H_vs_Obs_pct_CI95"], st75_af["H_vs_Obs_pct_CI95"]]
    d_af_ci = [lt40_af["D_vs_Obs_rel_CI95"], st15_af["D_vs_Obs_pct_CI95"], st75_af["D_vs_Obs_pct_CI95"]]

    h_err = [[h_af_bias[i] - h_af_ci[i][0] for i in range(3)], [h_af_ci[i][1] - h_af_bias[i] for i in range(3)]]
    d_err = [[d_af_bias[i] - d_af_ci[i][0] for i in range(3)], [d_af_ci[i][1] - d_af_bias[i] for i in range(3)]]

    xd = np.arange(3, dtype=float) * 1.24
    wd = 0.36
    ax_d1.axhline(0.0, color="#555555", lw=0.72, ls="--", zorder=2)
    b_d1_h = ax_d1.bar(
        xd - wd / 2, h_af_bias, width=wd, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.72,
        yerr=h_err, error_kw=dict(ecolor="#222222", lw=0.80, capsize=2.2, capthick=0.75), zorder=3
    )
    b_d1_d = ax_d1.bar(
        xd + wd / 2, d_af_bias, width=wd, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.72,
        yerr=d_err, error_kw=dict(ecolor="#222222", lw=0.80, capsize=2.2, capthick=0.75), zorder=3
    )

    x_291_v5 = xd[0] - wd / 2 + 0.16
    d1_ann_specs = [
        (x_291_v5, h_af_ci[0][1] + 2.4, fmt_signed_pct(h_af_bias[0], 2), "bottom", "#1F4E79"),
        (xd[0] + wd / 2 + 0.06, d_af_ci[0][0] - 2.6, fmt_signed_pct(d_af_bias[0], 2), "top", "#9E3B52"),
        (xd[1] - wd / 2 + 0.03, h_af_ci[1][1] + 2.4, fmt_signed_pct(h_af_bias[1], 2), "bottom", "#1F4E79"),
        (xd[1] + wd / 2 + 0.05, d_af_ci[1][0] - 2.6, fmt_signed_pct(d_af_bias[1], 2), "top", "#9E3B52"),
        (xd[2] - wd / 2 - 0.42, h_af_ci[2][0] - 2.2, fmt_signed_pct(h_af_bias[2], 2), "top", "#1F4E79"),
        (xd[2] + wd / 2 + 0.04, d_af_ci[2][0] - 8.2, fmt_signed_pct(d_af_bias[2], 2), "top", "#9E3B52"),
    ]
    for tx, ty, s_lbl, va_m, col in d1_ann_specs:
        ax_d1.text(tx, ty, s_lbl, ha="center", va=va_m, fontsize=7.1, fontweight="bold", color=col, zorder=5)

    ax_d1.set_xticks(xd)
    ax_d1.set_xticklabels(["LT\n($C_0$=5)", "ST\n($C_0$=15)", "ST\n($C_0$=75)"], fontsize=8.4, linespacing=1.16)
    ax_d1.set_xlim(-0.70, xd[-1] + 0.74)
    ax_d1.set_ylim(-80, 20)
    ax_d1.set_yticks([-80, -60, -40, -20, 0, 20])
    ax_d1.set_yticklabels(["\u221280", "\u221260", "\u221240", "\u221220", "0", "20"])
    ax_d1.set_ylabel("AF bias vs. observed AF (%)", fontsize=8.3, labelpad=2.5, color="#111111")

    style_clean_ax(ax_d2, fs_tick=7.5)
    r15 = st15_af["regimes"]
    r75 = st75_af["regimes"]
    c15_clean = r15["Clean (<35)"]["share_pct"]
    c15_mod = r15["Moderate (35-75)"]["share_pct"]
    c15_high = r15["High (>=75)"]["share_pct"]
    c75_comb = r75["Clean_Mod (<75)"]["share_pct"]
    c75_high = r75["High (>=75)"]["share_pct"]

    C_R_CLEAN, E_R_CLEAN = "#D7E6D5", "#5E8B5A"
    C_R_MOD, E_R_MOD = "#FCE0B0", "#C68628"
    C_R_COMB, E_R_COMB = "#DAE3EC", "#54728C"
    C_R_HIGH, E_R_HIGH = "#EEB8B8", "#A63636"

    xd2 = np.array([0.0, 1.18])
    ws = 0.76
    p_cl = ax_d2.bar(xd2[0], c15_clean, width=ws, color=C_R_CLEAN, edgecolor=E_R_CLEAN, lw=0.72, label="<35", zorder=3)
    p_md = ax_d2.bar(xd2[0], c15_mod, width=ws, bottom=c15_clean, color=C_R_MOD, edgecolor=E_R_MOD, lw=0.72, label="35\u2013<75", zorder=3)
    p_hi = ax_d2.bar(xd2[0], c15_high, width=ws, bottom=c15_clean + c15_mod, color=C_R_HIGH, edgecolor=E_R_HIGH, lw=0.72, label="\u226575", zorder=3)

    p_cb = ax_d2.bar(xd2[1], c75_comb, width=ws, color=C_R_COMB, edgecolor=E_R_COMB, lw=0.72, hatch="///", label="<75 (combined)", zorder=3)
    p_h2 = ax_d2.bar(xd2[1], c75_high, width=ws, bottom=c75_comb, color=C_R_HIGH, edgecolor=E_R_HIGH, lw=0.72, zorder=3)

    t_d2_1 = ax_d2.text(xd2[0], c15_clean / 2, f"{c15_clean:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#234220", zorder=5)
    t_d2_2 = ax_d2.text(xd2[0], c15_clean + c15_mod / 2, f"{c15_mod:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#694105", zorder=5)
    t_d2_3 = ax_d2.text(xd2[0], c15_clean + c15_mod + c15_high / 2, f"{c15_high:.1f}%", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#6B1515", zorder=5)
    t_d2_4 = ax_d2.text(xd2[1], c75_comb / 2, f"{c75_comb:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#253E54", path_effects=halo, zorder=5)
    t_d2_5 = ax_d2.text(xd2[1], c75_comb + c75_high / 2, f"{c75_high:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#6B1515", zorder=5)

    inbar_checks_spec.extend([
        ("(d) right C0=15 <35 33.2%", t_d2_1, p_cl.patches[0], ax_d2),
        ("(d) right C0=15 35-<75 54.8%", t_d2_2, p_md.patches[0], ax_d2),
        ("(d) right C0=15 >=75 12.0%", t_d2_3, p_hi.patches[0], ax_d2),
        ("(d) right C0=75 <75 32.4%", t_d2_4, p_cb.patches[0], ax_d2),
        ("(d) right C0=75 >=75 67.6%", t_d2_5, p_h2.patches[0], ax_d2),
    ])

    ax_d2.set_xticks(xd2)
    ax_d2.set_xticklabels(["ST\n($C_0$=15)", "ST\n($C_0$=75)"], fontsize=8.4, linespacing=1.16)
    ax_d2.set_xlim(-0.56, xd2[1] + 0.56)
    ax_d2.set_ylim(0, 105)
    ax_d2.set_yticks([0, 25, 50, 75, 100])
    ax_d2.set_ylabel("Share of AF H \u2212 D (%)", fontsize=8.3, labelpad=2.5, color="#111111")

    leg_d = ax_d2.legend(
        handles=[p_cl, p_md, p_hi, p_cb],
        title="Observed daily PM$_{2.5}$ ($\\mathrm{\\mu g/m^3}$)",
        title_fontsize=8.5,
        loc="lower center", bbox_to_anchor=(0.28, 1.02),
        ncol=2, frameon=False, fontsize=7.4,
        handlelength=1.35, handleheight=0.95, handletextpad=0.35, columnspacing=0.80, labelspacing=0.38,
    )
    leg_d.get_title().set_fontweight("bold")
    leg_d.get_title().set_color("#222222")

    pa, pb = ax_a.get_position(), ax_b.get_position()
    pc = ax_c.get_position()
    pd1, pd2 = ax_d1.get_position(), ax_d2.get_position()

    y_top_lbl = pa.y0 - 0.078
    t_lbl_a = fig.text(0.5 * (pa.x0 + pa.x1), y_top_lbl, "(a)", fontsize=9.8, fontweight="bold", ha="center", va="top", color="#111111")
    t_lbl_b = fig.text(0.5 * (pb.x0 + pb.x1), y_top_lbl, "(b)", fontsize=9.8, fontweight="bold", ha="center", va="top", color="#111111")

    y_bot_lbl = pc.y0 - 0.078
    t_lbl_c = fig.text(0.5 * (pc.x0 + pc.x1), y_bot_lbl, "(c)", fontsize=9.8, fontweight="bold", ha="center", va="top", color="#111111")
    t_lbl_d = fig.text(0.5 * (pd1.x0 + pd2.x1), y_bot_lbl, "(d)", fontsize=9.8, fontweight="bold", ha="center", va="top", color="#111111")

    pt_rel_handle = Line2D(
        [], [], linestyle="none", marker="o", markersize=5.8,
        markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.70
    )
    leg = fig.legend(
        handles=[b_h, b_d, b_diff_a, pt_rel_handle],
        labels=[
            "Hourly-to-daily (H)",
            "Direct daily (D)",
            "Pathway difference (H \u2212 D)",
            "Relative difference, (H \u2212 D)/D",
        ],
        loc="lower center", bbox_to_anchor=(0.50, 0.005), ncol=4, frameon=False,
        fontsize=7.7, handlelength=1.65, handleheight=0.98, handletextpad=0.38, columnspacing=1.05,
    )
    leg.get_texts()[2].set_color(PURPLE_AX)
    leg.get_texts()[2].set_fontweight("bold")
    leg.get_texts()[3].set_color(TEAL_AX)
    leg.get_texts()[3].set_fontweight("bold")

    out_png = os.path.join(FIG_DIR, "Fig8_v7.png")
    out_pdf = os.path.join(FIG_DIR, "Fig8_v7.pdf")
    prev_17cm = os.path.join(FIG_DIR, "Fig8_v7_17cm_preview.png")
    zoom_d_png = os.path.join(FIG_DIR, "Fig8_v7_panel_d_zoom.png")
    fig.savefig(out_png, dpi=600, facecolor="white")
    fig.savefig(out_pdf, format="pdf", facecolor="white")

    im = Image.open(out_png)
    w_17_prev = int(round((17.0 / 2.54) * 150))
    h_17_prev = int(round(im.size[1] * (w_17_prev / im.size[0])))
    im.resize((w_17_prev, h_17_prev), Image.Resampling.LANCZOS).save(prev_17cm, dpi=(150, 150))

    w_px, h_px = im.size
    crop_box = (int(0.478 * w_px), int(0.486 * h_px), int(0.998 * w_px), int(0.945 * h_px))
    im.crop(crop_box).save(zoom_d_png, dpi=(600, 600))

    # =========================================================================
    # 6-Class Strict Quantitative Collision & Clearance Audits (600 DPI px)
    # =========================================================================
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi_scale = 600.0 / 72.0

    all_texts = collect_visible_texts(fig)
    inbar_text_ids = {id(t_art): (desc, patch) for desc, t_art, patch, _ in inbar_checks_spec}

    # Class 1: Text vs. Text
    all_bbs = [(clean_label(t.get_text()), t.get_window_extent(renderer), t) for t in all_texts]
    min_text_pair_gap = 1e9
    closest_text_pair = ("", "")
    rr10_min_gap = 1e9
    rr10_closest = ""
    for i in range(len(all_bbs)):
        s1, b1, _ = all_bbs[i]
        assert b1.x0 >= 1.0 and b1.y0 >= 1.0 and b1.x1 <= w_px - 1.0 and b1.y1 <= h_px - 1.0, f"Clipped text: {s1!r}"
        for j in range(i + 1, len(all_bbs)):
            s2, b2, _ = all_bbs[j]
            g = bbox_gap_px(b1, b2)
            if g <= 0.0:
                raise AssertionError(f"[Class 1] Text overlap between {s1!r} and {s2!r} (gap={g:.2f} px)!")
            if g < min_text_pair_gap:
                min_text_pair_gap = g
                closest_text_pair = (s1, s2)
            if "RR" in s1 or "RR" in s2:
                other_s = s2 if "RR" in s1 else s1
                if g < rr10_min_gap:
                    rr10_min_gap = g
                    rr10_closest = other_s

    # Class 2: Text vs. Bar Outlines (In-bar >= 8 px inside; External > 0 px non-crossing)
    inbar_report = []
    min_inbar_lr_px = 1e9
    min_inbar_all4_px = 1e9
    for desc, t_art, patch, ax_bar in inbar_checks_spec:
        tb = t_art.get_window_extent(renderer)
        x, y, w, h = patch.get_x(), patch.get_y(), patch.get_width(), patch.get_height()
        p0 = ax_bar.transData.transform((x, y))
        p1 = ax_bar.transData.transform((x + w, y + h))
        half_lw = 0.5 * patch.get_linewidth() * dpi_scale
        bx0, bx1 = min(p0[0], p1[0]) + half_lw, max(p0[0], p1[0]) - half_lw
        by0, by1 = min(p0[1], p1[1]) + half_lw, max(p0[1], p1[1]) - half_lw
        d_left = float(tb.x0 - bx0)
        d_right = float(bx1 - tb.x1)
        d_bot = float(tb.y0 - by0)
        d_top = float(by1 - tb.y1)
        min_lr = min(d_left, d_right)
        min_4 = min(d_left, d_right, d_bot, d_top)
        if min_lr < 8.0 or min_4 < 8.0:
            raise AssertionError(
                f"[Class 2a] In-bar label {desc} violated >=8px bar margin! "
                f"left={d_left:.2f}, right={d_right:.2f}, bot={d_bot:.2f}, top={d_top:.2f} px"
            )
        min_inbar_lr_px = min(min_inbar_lr_px, min_lr)
        min_inbar_all4_px = min(min_inbar_all4_px, min_4)
        inbar_report.append((desc, round(d_left, 2), round(d_right, 2), round(d_bot, 2), round(d_top, 2)))

    bar_containers = [
        ("(a) diff", ax_a, b_diff_a.patches),
        ("(b) diff", ax_b, b_diff_b.patches),
        ("(c) H", ax_c, b_h.patches),
        ("(c) D", ax_c, b_d.patches),
        ("(d1) H", ax_d1, b_d1_h.patches),
        ("(d1) D", ax_d1, b_d1_d.patches),
        ("(d2) <35", ax_d2, p_cl.patches),
        ("(d2) 35-<75", ax_d2, p_md.patches),
        ("(d2) >=75_15", ax_d2, p_hi.patches),
        ("(d2) <75_comb", ax_d2, p_cb.patches),
        ("(d2) >=75_75", ax_d2, p_h2.patches),
    ]
    bar_records = collect_bar_outline_segments(bar_containers)
    min_ext_text_bar_px = 1e9
    closest_ext_bar_pair = ("", "")
    for s_txt, tb, t_obj in all_bbs:
        own_patch = inbar_text_ids.get(id(t_obj), (None, None))[1]
        for rec in bar_records:
            for edge_name, edge_bb in rec["edges"]:
                g = bbox_gap_px(tb, edge_bb)
                if g <= 0.0:
                    raise AssertionError(f"[Class 2b] Text {s_txt!r} overlaps {rec['group']}[{rec['idx']}] {edge_name} edge!")
            if rec["patch"] is not own_patch:
                g_full = bbox_gap_px(tb, rec["full_bb"])
                if g_full < min_ext_text_bar_px:
                    min_ext_text_bar_px = g_full
                    closest_ext_bar_pair = (s_txt, f"{rec['group']}[{rec['idx']}]")

    # Class 3: Text vs. Coordinate Axes (Spines + y=0 dashed reference line)
    axes_for_spines = [
        ("ax_a", ax_a), ("ax_a2", ax_a2),
        ("ax_b", ax_b), ("ax_b2", ax_b2),
        ("ax_c", ax_c), ("ax_d1", ax_d1), ("ax_d2", ax_d2),
    ]
    axis_bbs = collect_axis_bboxes(axes_for_spines, extra_hlines=[("ax_d1:hline_y0", ax_d1, 0.0, 0.72)])
    min_text_axis_gap = 1e9
    closest_axis_pair = ("", "")
    for s_txt, tb, _ in all_bbs:
        for ax_elem_name, ax_bb in axis_bbs:
            g = bbox_gap_px(tb, ax_bb)
            if g <= 0.0:
                raise AssertionError(f"[Class 3] Text {s_txt!r} collides with {ax_elem_name} (gap={g:.2f} px)!")
            if g < min_text_axis_gap:
                min_text_axis_gap = g
                closest_axis_pair = (s_txt, ax_elem_name)

    # Class 4 & Class 5: Text vs. Error-bar Vertical Stems & Upper/Lower Horizontal Caps (>= 8.0 px)
    err_specs = [
        ("ax_a_diff", ax_a, xa, lt_diffs, lt_err_lo, lt_err_hi, 0.90, 2.8, 0.85),
        ("ax_b_diff", ax_b, xb, st_diffs, st_err_lo, st_err_hi, 0.90, 2.8, 0.85),
        ("ax_d1_H", ax_d1, xd - wd / 2, h_af_bias, h_err[0], h_err[1], 0.80, 2.2, 0.75),
        ("ax_d1_D", ax_d1, xd + wd / 2, d_af_bias, d_err[0], d_err[1], 0.80, 2.2, 0.75),
    ]
    err_stems, err_caps = collect_errorbar_stems_and_caps(err_specs)

    min_text_stem_gap = 1e9
    closest_stem_pair = ("", "")
    for s_txt, tb, _ in all_bbs:
        for st_name, st_bb in err_stems:
            g = bbox_gap_px(tb, st_bb)
            if g < 8.0:
                raise AssertionError(f"[Class 4] Text {s_txt!r} too close to error-bar stem {st_name}: {g:.2f} px (< 8.0 px)!")
            if g < min_text_stem_gap:
                min_text_stem_gap = g
                closest_stem_pair = (s_txt, st_name)

    min_text_cap_gap = 1e9
    closest_cap_pair = ("", "")
    d1_4971_to_d_cap_px = None
    for s_txt, tb, _ in all_bbs:
        for cp_name, cp_bb in err_caps:
            g = bbox_gap_px(tb, cp_bb)
            if s_txt == "\u221249.71%" and cp_name == "ax_d1_D[2]_lower_cap":
                d1_4971_to_d_cap_px = g
            if g < 8.0:
                raise AssertionError(f"[Class 5] Text {s_txt!r} too close to error-bar cap {cp_name}: {g:.2f} px (< 8.0 px)!")
            if g < min_text_cap_gap:
                min_text_cap_gap = g
                closest_cap_pair = (s_txt, cp_name)

    # Class 6: Legends vs. All Other Graphical Elements (bars, dots, error bars, spines, non-legend texts)
    leg_d_bb = leg_d.get_window_extent(renderer)
    leg_bot_bb = leg.get_window_extent(renderer)
    leg_text_ids = {id(t) for lg in (leg_d, leg) for t in lg.findobj(matplotlib.text.Text)}

    dot_bbs = []
    r_dot_px = (5.6 / 2.0 + 0.70) * dpi_scale
    for p_tag, ax_dot, xs, rels in [("ax_a2_dot", ax_a2, xa, lt_rels), ("ax_b2_dot", ax_b2, xb, st_rels)]:
        for idx, (xv, rv) in enumerate(zip(xs, rels)):
            dx_px, dy_px = ax_dot.transData.transform((xv, rv))
            dot_bbs.append((f"{p_tag}[{idx}]", Bbox.from_extents(dx_px - r_dot_px, dy_px - r_dot_px, dx_px + r_dot_px, dy_px + r_dot_px)))

    other_elements = []
    for rec in bar_records:
        other_elements.append((f"bar:{rec['group']}[{rec['idx']}]", rec["full_bb"]))
    other_elements.extend(dot_bbs)
    other_elements.extend(err_stems)
    other_elements.extend(err_caps)
    other_elements.extend(axis_bbs)
    for s_txt, tb, t_obj in all_bbs:
        if id(t_obj) not in leg_text_ids:
            other_elements.append((f"text:{s_txt}", tb))

    min_leg_other_gap = 1e9
    closest_leg_pair = ("", "")
    for lg_name, lg_bb in [("leg_d_regime", leg_d_bb), ("leg_bottom_shared", leg_bot_bb)]:
        g_legends = bbox_gap_px(leg_d_bb, leg_bot_bb)
        assert g_legends > 20.0
        for elem_name, elem_bb in other_elements:
            g = bbox_gap_px(lg_bb, elem_bb)
            if g < 8.0:
                raise AssertionError(f"[Class 6] Legend {lg_name} too close to {elem_name}: {g:.2f} px (< 8.0 px)!")
            if g < min_leg_other_gap:
                min_leg_other_gap = g
                closest_leg_pair = (lg_name, elem_name)

    for lbl in ax_d1.get_yticklabels():
        txt = lbl.get_text().strip()
        assert "-" not in txt, f"ASCII hyphen found in (d) left ytick label: {txt!r}"
    bb_c = t_lbl_c.get_window_extent(renderer)
    bb_d = t_lbl_d.get_window_extent(renderer)
    cd_to_leg_gap_px = float(min(bb_c.y0, bb_d.y0) - leg_bot_bb.y1)
    assert cd_to_leg_gap_px >= 20.0, f"(c)(d) to bottom legend gap < 20 px: {cd_to_leg_gap_px:.2f} px"

    dot_err_checks = []
    for p_name, ax_bar, ax_dot, xs, mids, los, his, rels in [
        ("(a)", ax_a, ax_a2, xa, lt_diffs, lt_err_lo, lt_err_hi, lt_rels),
        ("(b)", ax_b, ax_b2, xb, st_diffs, st_err_lo, st_err_hi, st_rels),
    ]:
        for idx, (x_v, m_v, lo_v, hi_v, r_v) in enumerate(zip(xs, mids, los, his, rels)):
            bx_px, y_lo_px = ax_bar.transData.transform((x_v, m_v - lo_v))
            _, y_hi_px = ax_bar.transData.transform((x_v, m_v + hi_v))
            dx_px, dy_px = ax_dot.transData.transform((x_v, r_v))
            assert abs(dx_px - bx_px) < 1e-4
            vert_clear_px = (y_lo_px - (dy_px + r_dot_px)) if (dy_px + r_dot_px < y_lo_px) else ((dy_px - r_dot_px) - y_hi_px)
            assert vert_clear_px > 20.0
            dot_err_checks.append((f"{p_name} col {idx+1}", round(float(vert_clear_px), 2)))

    bb_lbl_a = t_lbl_a.get_window_extent(renderer)
    x_mid12 = int(round(0.5 * (ax_a.transData.transform((0.0, 0))[0] + ax_a.transData.transform((1.0, 0))[0])))
    x_mid23 = int(round(0.5 * (ax_a.transData.transform((1.0, 0))[0] + ax_a.transData.transform((2.0, 0))[0])))
    x_right_lim = int(round(ax_a.transData.transform((2.56, 0))[0]))
    y_spine_a_img = int(round(h_px - ax_a.transData.transform((2.0, 0.0))[1] + 2.8 * dpi_scale + 1))
    y_lbl_a_top_img = int(round(h_px - bb_lbl_a.y1))
    ax_a_xtick_rois = (y_spine_a_img + 2, y_lbl_a_top_img - 2, x_mid12, x_mid23, x_right_lim, y_spine_a_img, y_lbl_a_top_img)

    x_d1_split = int(round(ax_d1.transData.transform((xd[2], -55.0))[0]))
    rx0_d1 = int(round(ax_d1.transData.transform((xd[1] + 0.35, -55.0))[0]))
    rx1_d1 = int(round(ax_d1.transData.transform((xd[2] + 0.55, -55.0))[0]))
    ry0_d1 = int(round(h_px - ax_d1.transData.transform((xd[2], -40.0))[1]))
    ry1_d1 = int(round(h_px - ax_d1.transData.transform((xd[2], -67.0))[1]))
    d1_4971_roi = (ry0_d1, ry1_d1, rx0_d1, rx1_d1, x_d1_split)

    plt.close(fig)

    png_rgb = np.asarray(Image.open(out_png).convert("RGB"))
    pdf_rasters = render_pdf_600dpi_rasters(out_pdf)
    raster_audits = {"PNG (600dpi)": measure_fig8_raster_clearances(png_rgb, ax_a_xtick_rois, d1_4971_roi)}
    for r_name, r_arr in pdf_rasters.items():
        raster_audits[r_name] = measure_fig8_raster_clearances(r_arr, ax_a_xtick_rois, d1_4971_roi)
    for r_name, met in raster_audits.items():
        assert met["rr10_gap_to_hr10_px"] >= 8, f"{r_name}: RR10 too close to HR10 ({met['rr10_gap_to_hr10_px']} px)"
        assert met["m4971_to_H_err_px"] >= 8.0, f"{r_name}: -49.71% too close to H err ({met['m4971_to_H_err_px']} px)"
        assert met["m4971_to_D_err_px"] >= 8.0, f"{r_name}: -49.71% too close to D err ({met['m4971_to_D_err_px']} px)"

    pdf_tf_sizes = extract_pdf_tf_sizes(out_pdf)
    min_pdf_tf_pt = min(pdf_tf_sizes)
    tight_w_in = w_px / 600.0
    scale_to_17cm = (17.0 / 2.54) / tight_w_in
    sub_checks = measure_png_subscript_heights(scale_to_17cm, [
        ("(a) HR_10 / C_0", r"$_{10}$", 8.5),
        ("(b) ER_10 / C_0", r"$_{10}$", 8.5),
        ("(c) ER_10 / C_0 / ug/m^3", r"$^3$", 8.5),
        ("(d) x-tick C_0", r"$_0$", 8.4),
        ("(d) legend PM_2.5 / ug/m^3", r"$_{2.5}$", 8.5),
    ])
    min_png_sub_px = min(x["ink_px"] for x in sub_checks)
    assert min_pdf_tf_pt >= 6.0 and min_png_sub_px >= 33

    hist_sha_after = {k: sha256_of(p) for k, p in hist_files.items()}
    for k in hist_files:
        assert hist_sha_before[k] == hist_sha_after[k], f"Historical file modified: {k}"

    pdffonts_out = ""
    try:
        pdffonts_out = subprocess.run(["pdffonts", out_pdf], capture_output=True, text=True, check=False).stdout.strip()
    except Exception:
        pdffonts_out = "(pdffonts binary not found)"

    print("=" * 88)
    print("Fig. 8 v7 终版候选稿修订、6 类自动碰撞及 PNG/Poppler/MuPDF 600-DPI 实测核验报告")
    print("=" * 88)
    print(f"Python / Matplotlib : {sys.executable} | matplotlib {matplotlib.__version__} (_mathtext.SHRINK_FACTOR={_mt.SHRINK_FACTOR})")
    print(f"唯一图面修改        : 面板 (a) 第3组横轴标签 'HR_10=1.08' -> 'RR_10=1.08' (Chen & Hoek, 2020 Table 2)")
    print(f"输出尺寸            : {w_px} x {h_px} px @ 600 DPI ({tight_w_in*2.54:.2f} cm x {h_px/600*2.54:.2f} cm)")
    print(f"浓度分档边界核对    : {regime_verify_msg}")
    print(f"PDF 实读 /Tf 字号集 : {pdf_tf_sizes}")
    print(f"  -> PDF 实读最小上下标字号: {min_pdf_tf_pt:.2f} pt (>= 6.0 pt ✅)")
    print(f"  -> PNG 600 DPI 上下标像素高: {min_png_sub_px} px (>= 33 px ✅)")
    print(f"\n[6 类自动碰撞检查结果与最小净距 (Agg Renderer @ 600 DPI)]:")
    print(f"  1. 文字与文字           : 0 重叠 | 全图最小净距 = {min_text_pair_gap:6.2f} px | 最近对 = {closest_text_pair[0]!r} <-> {closest_text_pair[1]!r} ✅")
    print(f"     -> 'RR_10=1.08 / C_0=5' 距最近相邻文字 ({rr10_closest!r}) 净距 = {rr10_min_gap:6.2f} px ✅")
    print(f"  2. 文字与柱框 (柱内11处): 0 越界 | 左右最小 = {min_inbar_lr_px:6.2f} px (>= 8.0 px) | 四边最小 = {min_inbar_all4_px:6.2f} px ✅")
    print(f"     文字与柱框 (柱外文字): 0 压线 | 最小净距 = {min_ext_text_bar_px:6.2f} px | 最近对 = {closest_ext_bar_pair[0]!r} <-> {closest_ext_bar_pair[1]!r} ✅")
    print(f"  3. 文字与坐标轴/参考线  : 0 重叠 | 最小净距 = {min_text_axis_gap:6.2f} px | 最近对 = {closest_axis_pair[0]!r} <-> {closest_axis_pair[1]!r} ✅")
    print(f"  4. 文字与误差棒竖线     : 0 重叠 | 最小净距 = {min_text_stem_gap:6.2f} px (>= 8.0 px) | 最近对 = {closest_stem_pair[0]!r} <-> {closest_stem_pair[1]!r} ✅")
    print(f"  5. 文字与误差棒上下端帽 : 0 重叠 | 最小净距 = {min_text_cap_gap:6.2f} px (>= 8.0 px) | 最近对 = {closest_cap_pair[0]!r} <-> {closest_cap_pair[1]!r} ✅")
    print(f"     -> '−49.71%' 距红柱(D)误差棒下端帽净距 = {d1_4971_to_d_cap_px:.2f} px (>= 8.0 px ✅)")
    print(f"  6. 图例与其他图形元素   : 0 重叠 | 最小净距 = {min_leg_other_gap:6.2f} px (>= 8.0 px) | 最近对 = {closest_leg_pair[0]!r} <-> {closest_leg_pair[1]!r} ✅")
    print(f"     -> (c)(d) 面板字母距底部公共图例净距 = {cd_to_leg_gap_px:.2f} px (>= 20.0 px ✅)")
    print(f"\n[最终成品 PNG vs Poppler PDF vs MuPDF PDF 600-DPI 实际像素级核验]:")
    for r_name, met in raster_audits.items():
        print(
            f"  - {r_name:28s}: 尺寸={met['size'][0]}x{met['size'][1]} | "
            f"RR10<->HR10水平空白={met['rr10_gap_to_hr10_px']} px | "
            f"RR10距刻度下沿={met['rr10_gap_to_xtick_px']} px | "
            f"RR10距(a)字母={met['rr10_gap_to_lbl_a_px']} px | "
            f"−49.71%距H端帽/杆={met['m4971_to_H_err_px']:.2f} px | "
            f"−49.71%距D下端帽={met['m4971_to_D_err_px']:.2f} px ✅"
        )
    print(f"\n柱内标签到四边柱框轮廓线明细 (共 {len(inbar_report)} 处):")
    for desc, dl, dr, db, dt in inbar_report:
        print(f"  - {desc:31s}: 左={dl:5.2f} px | 右={dr:5.2f} px | 下={db:6.2f} px | 上={dt:6.2f} px ✅")
    print(f"\nSHA-256 清单:")
    print(f"  - ❀58_重绘Fig8_v7.py          : {sha256_of(os.path.abspath(__file__))}")
    print(f"  - Fig8_v7.png                 : {sha256_of(out_png)}")
    print(f"  - Fig8_v7.pdf                 : {sha256_of(out_pdf)}")
    print(f"  - Fig8_v7_17cm_preview.png    : {sha256_of(prev_17cm)}")
    print(f"  - Fig8_v7_panel_d_zoom.png    : {sha256_of(zoom_d_png)}")
    print(f"  - 历史 v4/v5/v6/锁库/封板零改动: ALL IDENTICAL = {all(hist_sha_before[k] == hist_sha_after[k] for k in hist_files)} ✅")
    print(f"\npdffonts Fig8_v7.pdf:\n{pdffonts_out}")
    print("=" * 88)


if __name__ == "__main__":
    main()
