#!/home/wangzonghan/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
❀59_绘制Graphical_Abstract_600dpi.py
运行环境说明：
  - Python 解释器：/home/wangzonghan/anaconda3/bin/python
  - Matplotlib 版本：matplotlib 3.10.8
  - 私有属性依赖说明：本脚本依赖 Matplotlib 内部私有属性 `matplotlib._mathtext.SHRINK_FACTOR = 0.80`
    控制数学上下标相对于父字号的缩放比例。

严格按实验室 Agent 拍板的 Elsevier Graphical Abstract 规范绘制：
1. 左栏：不出现 "21/20 特征"、depth、K；措辞严格对齐已封板 Fig. 2（Hourly-to-Daily (H): Predict-then-Aggregate；
   Direct Daily (D): Smooth-then-Predict；254 Train & Validation, 44 Test Stations）。
2. 中栏：仅绘制 40 站冬季重污染过程曲线（Dec 16–23, 2025，明确标明 40 Sites；全年验证为 44-Site Validation）；
   不画 RMSE 柱状图，以大号字体呈现：全样本 8.86 vs 9.54 μg/m³ (−7.0%)，≥75 μg/m³ 21.72 vs 24.34 μg/m³ (−10.8%)。
3. 右栏：纯数字信息块，不画微型小图；人口标为 "333 million"；年均 PWE 33.31 vs 32.17 μg/m³ (+3.5%)；
   人均超标天数 17.44 vs 15.16 days (+15.1%)；长期 +21,151 (+3.54%)；短期 +1,104 (+6.25%)；
   死亡差异严格表述为“路径选择带来的差值（Deaths: Pathway H − D）”与“短期相对差更大（Larger short-term rel. diff.）”，
   绝不出现“D 低估”“H 更准”“短期敏感性更高”等表述。
4. 小数位严格与来源图一致（PWE、超标天数 1 位小数，GBD 死亡相对差 2 位小数）。
5. 物理与像素规格：按 ~13.0 cm 宽、严格 2.5 : 1 宽高比设计（5.125 in × 2.050 in @ 600 DPI -> 3075 × 1230 px，
   13.02 cm × 5.21 cm，远超 1328 × 531 px）；图内不写 "Graphical abstract"；全部正文 >= 10.0 pt、关键数字 >= 14.0 pt；
   输出 Graphical_Abstract.tif (600 DPI LZW TIFF)、Graphical_Abstract.pdf (矢量内嵌字体)、
   Graphical_Abstract_preview.png (预览 PNG) 及 Graphical_Abstract_500x200_thumb.png (500×200 缩略图)。
"""
import hashlib, json, os, re, subprocess, sys, zlib
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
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


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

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

    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    fig.patch.set_facecolor("white")

    ax0 = fig.add_axes([0, 0, 1, 1])
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")

    c1_x, c1_w = 0.004, 0.277
    c2_x, c2_w = 0.293, 0.348
    c3_x, c3_w = 0.653, 0.343
    cy0, ch = 0.016, 0.968

    col_boxes = []
    for cx, cw in [(c1_x, c1_w), (c2_x, c2_w), (c3_x, c3_w)]:
        add_round_box(ax0, cx, cy0, cw, ch, fc="#FFFFFF", ec=COL_BORDER, lw=1.05, ls="-", rad=0.014, zorder=1)
        col_boxes.append((cx, cy0, cx + cw, cy0 + ch))

    for ax_start, ax_end in [(c1_x + c1_w + 0.0015, c2_x - 0.0015), (c2_x + c2_w + 0.0015, c3_x - 0.0015)]:
        arr = FancyArrowPatch(
            (ax_start, 0.50), (ax_end, 0.50),
            arrowstyle="-|>,head_length=3.5,head_width=2.1",
            lw=1.25, color="#475569", transform=ax0.transAxes, zorder=5
        )
        ax0.add_patch(arr)

    key_number_artists = []
    box_containment_checks = []

    # LEFT COLUMN
    c1_mid = c1_x + c1_w / 2
    t = ax0.text(c1_mid, 0.928, "1-km Dual-Pathway", ha="center", va="center",
                 fontsize=10.2, fontweight="bold", color=INK)
    box_containment_checks.append((t, col_boxes[0]))

    p1_bx = (c1_x + 0.004, 0.585, c1_w - 0.008, 0.285)
    add_round_box(ax0, *p1_bx, fc=P1_FILL, ec=P1_LINE, lw=1.10, rad=0.011, zorder=2)
    t1 = ax0.text(c1_mid, 0.788, "Hourly-to-Daily (H)", ha="center", va="center",
                  fontsize=10.2, fontweight="bold", color=P1_LINE, zorder=4)
    t2 = ax0.text(c1_mid, 0.662, "Predict-then-Aggregate", ha="center", va="center",
                  fontsize=10.0, color=INK, zorder=4)
    for ti in (t1, t2):
        box_containment_checks.append((ti, (p1_bx[0], p1_bx[1], p1_bx[0] + p1_bx[2], p1_bx[1] + p1_bx[3])))

    p2_bx = (c1_x + 0.004, 0.270, c1_w - 0.008, 0.285)
    add_round_box(ax0, *p2_bx, fc=P2_FILL, ec=P2_LINE, lw=1.05, ls="--", rad=0.011, zorder=2)
    t3 = ax0.text(c1_mid, 0.473, "Direct Daily (D)", ha="center", va="center",
                  fontsize=10.2, fontweight="bold", color="#4A433D", zorder=4)
    t4 = ax0.text(c1_mid, 0.347, "Smooth-then-Predict", ha="center", va="center",
                  fontsize=10.0, color=INK, zorder=4)
    for ti in (t3, t4):
        box_containment_checks.append((ti, (p2_bx[0], p2_bx[1], p2_bx[0] + p2_bx[2], p2_bx[1] + p2_bx[3])))

    sh_bx = (c1_x + 0.004, 0.036, c1_w - 0.008, 0.205)
    add_round_box(ax0, *sh_bx, fc="#F8FAFC", ec="#64748B", lw=0.95, rad=0.010, zorder=2)
    t5 = ax0.text(c1_mid, 0.180, "254 Train & Validation", ha="center", va="center",
                  fontsize=10.0, color=INK, zorder=4)
    t6 = ax0.text(c1_mid, 0.090, "44 Test Stations", ha="center", va="center",
                  fontsize=10.0, fontweight="bold", color=P1_LINE, zorder=4)
    for ti in (t5, t6):
        box_containment_checks.append((ti, (sh_bx[0], sh_bx[1], sh_bx[0] + sh_bx[2], sh_bx[1] + sh_bx[3])))

    # MIDDLE COLUMN
    c2_mid = c2_x + c2_w / 2
    t = ax0.text(c2_mid, 0.928, "44-Site Validation (2025)", ha="center", va="center",
                 fontsize=10.2, fontweight="bold", color=INK)
    box_containment_checks.append((t, col_boxes[1]))

    t = ax0.text(c2_mid, 0.850, "Dec 16\u201323 Haze (40 Sites)", ha="center", va="center",
                 fontsize=10.0, color=MUTED)
    box_containment_checks.append((t, col_boxes[1]))

    ax_ts = fig.add_axes([c2_x + 0.061, 0.500, c2_w - 0.092, 0.285])
    ax_ts.set_facecolor("white")
    ax_ts.spines["top"].set_visible(False)
    ax_ts.spines["right"].set_visible(False)
    ax_ts.spines["left"].set_linewidth(0.85)
    ax_ts.spines["bottom"].set_linewidth(0.85)

    x_ep = np.arange(len(ep))
    ax_ts.axhline(75.0, color="#94A3B8", lw=0.80, ls=":", zorder=1)
    l_obs, = ax_ts.plot(x_ep, ep["obs_mean"], color="#222222", lw=1.60, label="Obs", zorder=4)
    l_h, = ax_ts.plot(x_ep, ep["hourly_agg_mean"], color="#0B68A8", lw=1.60, label="H", zorder=5)
    l_d, = ax_ts.plot(x_ep, ep["direct_daily_mean"], color="#D63B3B", lw=1.50, ls="--", label="D", zorder=4)

    ax_ts.set_xlim(-0.2, 7.2)
    ax_ts.set_ylim(15, 134)
    ax_ts.set_yticks([25, 75])
    ax_ts.set_yticklabels(["25", "75"], fontsize=10.0)
    ax_ts.set_xticks([0, 7])
    ax_ts.set_xticklabels(["Dec 16", "Dec 23"], fontsize=10.0)
    ax_ts.tick_params(axis="both", length=2.6, width=0.80, pad=2.0, colors=INK)
    ax_ts.set_ylabel("PM$_{2.5}$", fontsize=10.0, fontweight="bold", labelpad=2.0, color=INK)

    ax_ts.legend(
        handles=[l_obs, l_h, l_d], loc="upper right", bbox_to_anchor=(1.02, 1.05),
        ncol=3, frameon=False, fontsize=10.0, handlelength=0.95, handletextpad=0.22, columnspacing=0.45
    )

    rm_bx = (c2_x + 0.004, 0.036, c2_w - 0.008, 0.360)
    add_round_box(ax0, *rm_bx, fc="#F5F9FD", ec="#93B5D9", lw=0.95, rad=0.011, zorder=2)
    rm_rect = (rm_bx[0], rm_bx[1], rm_bx[0] + rm_bx[2], rm_bx[1] + rm_bx[3])
    ax0.plot([c2_mid, c2_mid], [0.052, 0.298], color="#CBD5E1", lw=0.85, zorder=3)

    c2_lx = c2_x + c2_w * 0.258
    c2_rx = c2_x + c2_w * 0.742

    t_rm_hdr = ax0.text(c2_mid, 0.348, "44-Site RMSE (\u03bcg/m\u00b3)", ha="center", va="center",
                        fontsize=10.0, fontweight="bold", color=INK, zorder=4)
    t_rm1_top = ax0.text(c2_lx, 0.262, "All days", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k1 = ax0.text(c2_lx, 0.172, "\u22127.0%", ha="center", va="center", fontsize=14.0, fontweight="bold", color=P1_LINE, zorder=4)
    t_rm1_bot = ax0.text(c2_lx, 0.082, "8.86 vs 9.54", ha="center", va="center", fontsize=10.0, color=INK, zorder=4)

    t_rm2_top = ax0.text(c2_rx, 0.262, "\u226575 \u03bcg/m\u00b3", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k2 = ax0.text(c2_rx, 0.172, "\u221210.8%", ha="center", va="center", fontsize=14.0, fontweight="bold", color="#A63636", zorder=4)
    t_rm2_bot = ax0.text(c2_rx, 0.082, "21.72 vs 24.34", ha="center", va="center", fontsize=10.0, color=INK, zorder=4)

    key_number_artists.extend([k1, k2])
    for ti in (t_rm_hdr, t_rm1_top, k1, t_rm1_bot, t_rm2_top, k2, t_rm2_bot):
        box_containment_checks.append((ti, rm_rect))

    # RIGHT COLUMN
    c3_mid = c3_x + c3_w / 2
    t = ax0.text(c3_mid, 0.928, "Eastern China: 333 million", ha="center", va="center",
                 fontsize=10.0, fontweight="bold", color=INK)
    box_containment_checks.append((t, col_boxes[2]))

    c3_lx = c3_x + c3_w * 0.258
    c3_rx = c3_x + c3_w * 0.742

    ex_bx = (c3_x + 0.004, 0.524, c3_w - 0.008, 0.358)
    add_round_box(ax0, *ex_bx, fc="#F5F9FD", ec="#93B5D9", lw=0.95, rad=0.011, zorder=2)
    ex_rect = (ex_bx[0], ex_bx[1], ex_bx[0] + ex_bx[2], ex_bx[1] + ex_bx[3])
    ax0.plot([c3_mid, c3_mid], [0.540, 0.786], color="#CBD5E1", lw=0.85, zorder=3)

    t_ex_hdr = ax0.text(c3_mid, 0.836, "Exposure (H vs. D)", ha="center", va="center",
                        fontsize=10.0, fontweight="bold", color=P1_LINE, zorder=4)
    t_ex1_top = ax0.text(c3_lx, 0.750, "PWE (\u03bcg/m\u00b3)", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k3 = ax0.text(c3_lx, 0.660, "+3.5%", ha="center", va="center", fontsize=14.0, fontweight="bold", color=P1_LINE, zorder=4)
    t_ex1_bot = ax0.text(c3_lx, 0.570, "33.31 vs 32.17", ha="center", va="center", fontsize=10.0, color=INK, zorder=4)

    t_ex2_top = ax0.text(c3_rx, 0.750, "\u226575 (days)", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k4 = ax0.text(c3_rx, 0.660, "+15.1%", ha="center", va="center", fontsize=14.0, fontweight="bold", color="#A63636", zorder=4)
    t_ex2_bot = ax0.text(c3_rx, 0.570, "17.44 vs 15.16", ha="center", va="center", fontsize=10.0, color=INK, zorder=4)
    for ti in (t_ex_hdr, t_ex1_top, k3, t_ex1_bot, t_ex2_top, k4, t_ex2_bot):
        box_containment_checks.append((ti, ex_rect))

    mt_bx = (c3_x + 0.004, 0.036, c3_w - 0.008, 0.466)
    add_round_box(ax0, *mt_bx, fc="#F8F5FC", ec="#B7A4D6", lw=0.95, rad=0.011, zorder=2)
    mt_rect = (mt_bx[0], mt_bx[1], mt_bx[0] + mt_bx[2], mt_bx[1] + mt_bx[3])
    ax0.plot([c3_mid, c3_mid], [0.145, 0.408], color="#D8CEE8", lw=0.85, zorder=3)

    t_mt_hdr = ax0.text(c3_mid, 0.456, "Deaths: Pathway H \u2212 D", ha="center", va="center",
                        fontsize=10.0, fontweight="bold", color=PURPLE_AX, zorder=4)
    t_mt1_top = ax0.text(c3_lx, 0.370, "Long-term", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k5 = ax0.text(c3_lx, 0.280, "+21,151", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PURPLE_AX, zorder=4)
    t_mt1_bot = ax0.text(c3_lx, 0.192, "+3.54%", ha="center", va="center", fontsize=10.2, fontweight="bold", color=TEAL_AX, zorder=4)

    t_mt2_top = ax0.text(c3_rx, 0.370, "Short-term", ha="center", va="center", fontsize=10.0, color=MUTED, zorder=4)
    k6 = ax0.text(c3_rx, 0.280, "+1,104", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PURPLE_AX, zorder=4)
    t_mt2_bot = ax0.text(c3_rx, 0.192, "+6.25%", ha="center", va="center", fontsize=10.2, fontweight="bold", color=TEAL_AX, zorder=4)

    t_mt_ft = ax0.text(c3_mid, 0.090, "Larger short-term rel. diff.", ha="center", va="center",
                       fontsize=10.0, color=INK, zorder=4)
    key_number_artists.extend([k3, k4, k5, k6])
    for ti in (t_mt_hdr, t_mt1_top, k5, t_mt1_bot, t_mt2_top, k6, t_mt2_bot, t_mt_ft):
        box_containment_checks.append((ti, mt_rect))

    out_png = os.path.join(FIG_DIR, "Graphical_Abstract_preview.png")
    out_tif = os.path.join(FIG_DIR, "Graphical_Abstract.tif")
    out_pdf = os.path.join(FIG_DIR, "Graphical_Abstract.pdf")
    out_thumb = os.path.join(FIG_DIR, "Graphical_Abstract_500x200_thumb.png")

    fig.savefig(out_png, dpi=DPI, facecolor="white")
    fig.savefig(out_pdf, format="pdf", facecolor="white")

    im = Image.open(out_png).convert("RGB")
    im.save(out_tif, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
    im.resize((500, 200), Image.Resampling.LANCZOS).save(out_thumb)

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
        for bad in ["predictors", "depth", "k=", "k =", "underestimat", "more accurate", "sensitivity"]:
            assert bad not in low, f"Forbidden phrase {bad!r} found in {s!r}"
        assert t_art.get_fontsize() >= 10.0, f"Body text below 10.0 pt at 13 cm: {s!r} ({t_art.get_fontsize()} pt)"

    for kt in key_number_artists:
        assert kt.get_fontsize() >= 14.0, f"Key number below 14.0 pt: {kt.get_text()!r}"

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
        assert m_min >= 8.0, (
            f"GA text {t_art.get_text()!r} too close to box border! "
            f"L={m_l:.1f}, R={m_r:.1f}, B={m_b:.1f}, T={m_t:.1f} px"
        )
        min_box_margin_px = min(min_box_margin_px, m_min)

    bbs = [(t_art.get_text().replace("\n", " / "), t_art.get_window_extent(renderer)) for t_art in vis_texts]
    min_gap = 1e9
    for i in range(len(bbs)):
        s1, b1 = bbs[i]
        assert b1.x0 >= 6.0 and b1.y0 >= 6.0 and b1.x1 <= W_PX - 6.0 and b1.y1 <= H_PX - 6.0, f"Clipped GA text: {s1!r}"
        for j in range(i + 1, len(bbs)):
            s2, b2 = bbs[j]
            if bboxes_overlap(b1, b2, pad=0.0):
                raise AssertionError(f"GA text overlap between {s1!r} and {s2!r}!")
            dx = max(0.0, b1.x0 - b2.x1, b2.x0 - b1.x1)
            dy = max(0.0, b1.y0 - b2.y1, b2.y0 - b1.y1)
            min_gap = min(min_gap, float(np.hypot(dx, dy)))

    plt.close(fig)
    pdf_tfs = extract_pdf_tf_sizes(out_pdf)
    pdffonts_out = ""
    try:
        pdffonts_out = subprocess.run(["pdffonts", out_pdf], capture_output=True, text=True, check=False).stdout.strip()
    except Exception:
        pdffonts_out = "(pdffonts binary not found)"

    print("=" * 80)
    print("Graphical Abstract (❀59) 全项定量核验报告")
    print("=" * 80)
    print(f"Python / Matplotlib : {sys.executable} | matplotlib {matplotlib.__version__}")
    print(f"物理与像素尺寸      : {W_PX} x {H_PX} px @ {DPI} DPI ({W_IN*2.54:.2f} cm x {H_IN*2.54:.2f} cm, 宽高比 = {W_PX/H_PX:.4f}:1 ✅)")
    print(f"缩略图尺寸          : 500 x 200 px (Graphical_Abstract_500x200_thumb.png ✅)")
    print(f"全图可见文字最小字号: {min(t.get_fontsize() for t in vis_texts):.2f} pt (>= 10.0 pt ✅)")
    print(f"关键数字字号        : {min(t.get_fontsize() for t in key_number_artists):.2f} pt (>= 14.0 pt ✅)")
    print(f"PDF 实读 /Tf 字号集 : {pdf_tfs}")
    print(f"文字-文字碰撞对数   : 0 对 (共 {len(bbs)} 个文字对象，最小净间距 = {min_gap:.2f} px ✅)")
    print(f"文字距所属框线最小距: {min_box_margin_px:.2f} px (>= 8.0 px ✅)")
    print(f"\nSHA-256 清单:")
    print(f"  - ❀59_绘制Graphical_Abstract_600dpi.py : {sha256_of(os.path.abspath(__file__))}")
    print(f"  - Graphical_Abstract.tif               : {sha256_of(out_tif)}")
    print(f"  - Graphical_Abstract.pdf               : {sha256_of(out_pdf)}")
    print(f"  - Graphical_Abstract_preview.png       : {sha256_of(out_png)}")
    print(f"  - Graphical_Abstract_500x200_thumb.png : {sha256_of(out_thumb)}")
    print(f"\npdffonts Graphical_Abstract.pdf:\n{pdffonts_out}")
    print("=" * 80)


if __name__ == "__main__":
    main()
