#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀58_重绘Fig8_v3_参数横轴独立圆点与17cm可读版_600dpi.py
按实验室 Agent 终审意见生成 Fig8_v3.png (600 DPI) / Fig8_v3.pdf (矢量嵌入字体) 及 17 cm 缩印核验图：
1. 统一 (a)(b) 横轴标签为效应参数 + 反事实阈值组合 (HR_10 / ER_10 + C_0)，去除文献/机构名（移入图注），两组主方案加粗；
2. 双轴图青色折线改为独立圆点（避免离散敏感性情景被误读为连续趋势），同步更新底部图例；删除百分比白底圆角框，适度降低紫色柱饱和度并采用极细白描边与位置避让；
3. (d) 右侧堆叠柱为 C_0=75 的 <75 合并组 (32.4%) 设置独立蓝灰配色与斜线纹理，新增 "<75 (combined)" 图例项，图例标题明确为 "Observed daily PM2.5 (μg/m³)"，左子图纵轴明确为 "AF bias vs. observed AF (%)"；
4. 直接按 17.0 cm (6.693 in) 期刊双栏物理尺寸设计画布与字号，确保 17 cm 最终印刷尺寸下普通文字 >= 7.1 pt、上下标 >= 5.7-6.0 pt，拉大上下排及底部子图编号与公共图例间距。
全程只读锁库结果，不覆盖历史版本。
"""
import json, os
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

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
    "axes.linewidth": 0.75,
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


def find_existing(cands):
    for p in cands:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing required input among: {cands}")


def style_clean_ax(ax, fs_tick=7.4):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(axis="both", top=False, right=False, labelsize=fs_tick, length=2.8, width=0.72, colors="#111111", pad=2.4)


def fmt_signed_pct(val, nd=2):
    sign = "+" if val >= 0 else "\u2212"
    return f"{sign}{abs(val):.{nd}f}%"


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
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

    # Exact 17.0 cm (6.693 in) physical double-column width
    W_FIG, H_FIG = 6.693, 5.64
    fig = plt.figure(figsize=(W_FIG, H_FIG), dpi=600)
    fig.patch.set_facecolor("white")

    gs_top = gridspec.GridSpec(1, 2, left=0.090, right=0.940, top=0.965, bottom=0.608, width_ratios=[0.80, 1.20], wspace=0.36)
    gs_bot = gridspec.GridSpec(1, 2, left=0.090, right=0.974, top=0.425, bottom=0.138, width_ratios=[0.90, 1.20], wspace=0.27)

    halo = [pe.withStroke(linewidth=1.20, foreground="white")]

    # =========================================================================
    # (a) Long-term parameter & threshold sensitivity
    # =========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    style_clean_ax(ax_a, fs_tick=7.4)
    lt_keys = ["s1_c0_0", "s1_c0_5", "s2_c0_5"]
    lt_xlabels = [
        "HR$_{10}$ = 1.11\n$C_0$ = 0",
        "HR$_{\\mathbf{10}}$ = 1.11\n$\\boldsymbol{C}_{\\mathbf{0}}$ = 5",
        "HR$_{10}$ = 1.08\n$C_0$ = 5",
    ]

    lt_diffs = [lt_sec[k]["mid"]["domain_H_minus_D"] for k in lt_keys]
    lt_rels = [lt_sec[k]["mid"]["rel_diff_pct"] for k in lt_keys]
    lt_err_lo = [lt_diffs[i] - lt_sec[lt_keys[i]]["low"]["domain_H_minus_D"] for i in range(3)]
    lt_err_hi = [lt_sec[lt_keys[i]]["high"]["domain_H_minus_D"] - lt_diffs[i] for i in range(3)]

    xa = np.arange(3)
    wa = 0.46
    b_diff = ax_a.bar(
        xa, lt_diffs, width=wa, color=C_DIFF, edgecolor=E_DIFF, lw=0.75,
        yerr=[lt_err_lo, lt_err_hi], error_kw=dict(ecolor=PURPLE_AX, lw=0.85, capsize=2.5, capthick=0.80), zorder=3
    )
    for i, (ad, hi_e) in enumerate(zip(lt_diffs, lt_err_hi)):
        ax_a.text(xa[i], ad + hi_e + 750, f"+{ad:,.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PURPLE_AX)

    ax_a.spines["left"].set_color(PURPLE_AX)
    ax_a.spines["left"].set_linewidth(0.95)
    ax_a.tick_params(axis="y", colors=PURPLE_AX, labelsize=7.4, width=0.82)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(lt_xlabels, fontsize=7.6, linespacing=1.18)
    ax_a.get_xticklabels()[1].set_fontweight("bold")
    ax_a.set_xlim(-0.56, 2.56)
    ax_a.set_ylim(0, 31500)
    ax_a.set_yticks([0, 10000, 20000, 30000])
    ax_a.set_yticklabels(["0", "10,000", "20,000", "30,000"])
    ax_a.set_ylabel("Long-term H \u2212 D (deaths)", fontsize=8.1, color=PURPLE_AX, fontweight="bold", labelpad=3)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.spines["right"].set_color(TEAL_AX)
    ax_a2.spines["right"].set_linewidth(0.95)
    ax_a2.tick_params(axis="y", top=False, right=True, labelsize=7.4, colors=TEAL_AX, length=2.8, width=0.82)
    ax_a2.plot(xa, lt_rels, linestyle="none", marker="o", markersize=5.4,
               markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.65, zorder=6)
    for i, rp in enumerate(lt_rels):
        ax_a2.text(
            xa[i], rp - 0.52, f"+{rp:.2f}%", ha="center", va="top",
            fontsize=7.3, fontweight="bold", color=TEAL_AX, path_effects=halo, zorder=7
        )
    ax_a2.set_ylim(0, 8.2)
    ax_a2.set_yticks([0, 2, 4, 6, 8])
    ax_a2.set_ylabel("Relative difference (%)", fontsize=8.1, color=TEAL_AX, fontweight="bold", labelpad=3.5)

    # =========================================================================
    # (b) Short-term parameter & threshold sensitivity (lag 0-1)
    # =========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
    style_clean_ax(ax_b, fs_tick=7.4)
    st_keys = ["s3_c0_0", "s3_c0_15", "s4_c0_15", "s3_c0_75"]
    st_xlabels = [
        "ER$_{10}$ = 0.41%\n$C_0$ = 0",
        "ER$_{\\mathbf{10}}$ = 0.41%\n$\\boldsymbol{C}_{\\mathbf{0}}$ = 15",
        "ER$_{10}$ = 0.22%\n$C_0$ = 15",
        "ER$_{10}$ = 0.41%\n$C_0$ = 75",
    ]

    st_diffs = [st_sec[k]["mid"]["domain_H_minus_D"] for k in st_keys]
    st_rels = [st_sec[k]["mid"]["rel_diff_pct"] for k in st_keys]
    st_err_lo = [st_diffs[i] - st_sec[st_keys[i]]["low"]["domain_H_minus_D"] for i in range(4)]
    st_err_hi = [st_sec[st_keys[i]]["high"]["domain_H_minus_D"] - st_diffs[i] for i in range(4)]

    xb = np.arange(4)
    wb = 0.46
    ax_b.bar(
        xb, st_diffs, width=wb, color=C_DIFF, edgecolor=E_DIFF, lw=0.75,
        yerr=[st_err_lo, st_err_hi], error_kw=dict(ecolor=PURPLE_AX, lw=0.85, capsize=2.5, capthick=0.80), zorder=3
    )
    for i, (ad, hi_e) in enumerate(zip(st_diffs, st_err_hi)):
        y_off = 45 if i < 3 else 55
        ax_b.text(xb[i], ad + hi_e + y_off, f"+{ad:,.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PURPLE_AX)

    ax_b.spines["left"].set_color(PURPLE_AX)
    ax_b.spines["left"].set_linewidth(0.95)
    ax_b.tick_params(axis="y", colors=PURPLE_AX, labelsize=7.4, width=0.82)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(st_xlabels, fontsize=7.4, linespacing=1.18)
    ax_b.get_xticklabels()[1].set_fontweight("bold")
    ax_b.set_xlim(-0.54, 3.54)
    ax_b.set_ylim(0, 1780)
    ax_b.set_yticks([0, 500, 1000, 1500])
    ax_b.set_yticklabels(["0", "500", "1,000", "1,500"])
    ax_b.set_ylabel("Short-term H \u2212 D (deaths)", fontsize=8.1, color=PURPLE_AX, fontweight="bold", labelpad=3)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.spines["right"].set_color(TEAL_AX)
    ax_b2.spines["right"].set_linewidth(0.95)
    ax_b2.tick_params(axis="y", top=False, right=True, labelsize=7.4, colors=TEAL_AX, length=2.8, width=0.82)
    ax_b2.plot(xb, st_rels, linestyle="none", marker="o", markersize=5.4,
               markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.65, zorder=6)
    b_rel_coords = [
        (xb[0], st_rels[0] - 0.90, "top"),
        (xb[1], st_rels[1] - 0.95, "top"),
        (xb[2], 3.85, "top"),
        (xb[3] - 0.04, st_rels[3] + 1.00, "bottom"),
    ]
    for rp, (tx, ty, va_m) in zip(st_rels, b_rel_coords):
        ax_b2.text(
            tx, ty, f"+{rp:.2f}%", ha="center", va=va_m,
            fontsize=7.3, fontweight="bold", color=TEAL_AX, path_effects=halo, zorder=7
        )
    ax_b2.set_ylim(0, 21.2)
    ax_b2.set_yticks([0, 5, 10, 15, 20])
    ax_b2.set_ylabel("Relative difference (%)", fontsize=8.1, color=TEAL_AX, fontweight="bold", labelpad=3.5)

    # =========================================================================
    # (c) Monthly short-term attributable deaths (Suite 3, C0 = 15)
    # =========================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    style_clean_ax(ax_c, fs_tick=7.3)
    xm = np.arange(12)
    wm = 0.37
    b_h = ax_c.bar(xm - wm / 2, mon_h, width=wm, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.68, zorder=3)
    b_d = ax_c.bar(xm + wm / 2, mon_d, width=wm, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.68, zorder=3)
    mon_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(mon_labels, fontsize=7.1)
    ax_c.set_xlim(-0.62, 11.62)
    ax_c.set_ylim(0, 4200)
    ax_c.set_yticks([0, 1000, 2000, 3000, 4000])
    ax_c.set_yticklabels(["0", "1,000", "2,000", "3,000", "4,000"])
    ax_c.set_ylabel("Monthly short-term deaths", fontsize=8.1, labelpad=3, color="#111111")
    ax_c.set_xlabel("Month in 2025 (ER$_{10}$ = 0.41%, $C_0$ = 15 $\\mathrm{\\mu g/m^3}$)", fontsize=7.8, labelpad=4.0, color="#111111")

    # =========================================================================
    # (d) Station observation AF benchmark (Left: AF bias vs. observed AF; Right: AF H-D regime share)
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0, 1], width_ratios=[1.28, 0.92], wspace=0.38)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    style_clean_ax(ax_d1, fs_tick=7.3)
    lt40_af = st44["LongTerm_Suite1_Annual_AF"]["FullYear_40_Stations_ge300d"]
    st15_af = st44["ShortTerm_Suite3_Lag01_SumAF"]["C0_15"]["af"]
    st75_af = st44["ShortTerm_Suite3_Lag01_SumAF"]["C0_75"]["af"]

    h_af_bias = [lt40_af["H_vs_Obs_rel_pct"], st15_af["H_vs_Obs_pct"], st75_af["H_vs_Obs_pct"]]
    d_af_bias = [lt40_af["D_vs_Obs_rel_pct"], st15_af["D_vs_Obs_pct"], st75_af["D_vs_Obs_pct"]]
    h_af_ci = [lt40_af["H_vs_Obs_rel_CI95"], st15_af["H_vs_Obs_pct_CI95"], st75_af["H_vs_Obs_pct_CI95"]]
    d_af_ci = [lt40_af["D_vs_Obs_rel_CI95"], st15_af["D_vs_Obs_pct_CI95"], st75_af["D_vs_Obs_pct_CI95"]]

    h_err = [[h_af_bias[i] - h_af_ci[i][0] for i in range(3)], [h_af_ci[i][1] - h_af_bias[i] for i in range(3)]]
    d_err = [[d_af_bias[i] - d_af_ci[i][0] for i in range(3)], [d_af_ci[i][1] - d_af_bias[i] for i in range(3)]]

    xd = np.arange(3) * 1.12
    wd = 0.36
    ax_d1.axhline(0.0, color="#555555", lw=0.72, ls="--", zorder=2)
    ax_d1.bar(xd - wd / 2, h_af_bias, width=wd, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.72,
              yerr=h_err, error_kw=dict(ecolor="#222222", lw=0.78, capsize=2.0, capthick=0.72), zorder=3)
    ax_d1.bar(xd + wd / 2, d_af_bias, width=wd, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.72,
              yerr=d_err, error_kw=dict(ecolor="#222222", lw=0.78, capsize=2.0, capthick=0.72), zorder=3)

    ax_d1.text(xd[0] - wd / 2 - 0.05, h_af_ci[0][1] + 2.0, fmt_signed_pct(h_af_bias[0], 2),
               ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1F4E79")
    ax_d1.text(xd[0] + wd / 2 + 0.07, d_af_ci[0][0] - 2.2, fmt_signed_pct(d_af_bias[0], 2),
               ha="center", va="top", fontsize=7.2, fontweight="bold", color="#9E3B52")
    ax_d1.text(xd[1] - wd / 2 - 0.03, h_af_ci[1][1] + 2.0, fmt_signed_pct(h_af_bias[1], 2),
               ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1F4E79")
    ax_d1.text(xd[1] + wd / 2 + 0.06, d_af_ci[1][0] - 2.2, fmt_signed_pct(d_af_bias[1], 2),
               ha="center", va="top", fontsize=7.2, fontweight="bold", color="#9E3B52")
    ax_d1.text(xd[2] - wd / 2 - 0.08, h_af_ci[2][0] - 1.8, fmt_signed_pct(h_af_bias[2], 2),
               ha="center", va="top", fontsize=7.1, fontweight="bold", color="#1F4E79")
    ax_d1.text(xd[2] + wd / 2 + 0.08, d_af_ci[2][0] - 5.8, fmt_signed_pct(d_af_bias[2], 2),
               ha="center", va="top", fontsize=7.1, fontweight="bold", color="#9E3B52")

    ax_d1.set_xticks(xd)
    ax_d1.set_xticklabels(["LT\n($C_0$ = 5)", "ST\n($C_0$ = 15)", "ST\n($C_0$ = 75)"], fontsize=7.4, linespacing=1.16)
    ax_d1.set_xlim(-0.62, xd[-1] + 0.68)
    ax_d1.set_ylim(-74, 19)
    ax_d1.set_yticks([-60, -40, -20, 0, 15])
    ax_d1.set_ylabel("AF bias vs. observed AF (%)", fontsize=8.1, labelpad=2.5, color="#111111")

    style_clean_ax(ax_d2, fs_tick=7.3)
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

    ws = 0.48
    p_cl = ax_d2.bar(0, c15_clean, width=ws, color=C_R_CLEAN, edgecolor=E_R_CLEAN, lw=0.72, label="<35", zorder=3)
    p_md = ax_d2.bar(0, c15_mod, width=ws, bottom=c15_clean, color=C_R_MOD, edgecolor=E_R_MOD, lw=0.72, label="35\u201375", zorder=3)
    p_hi = ax_d2.bar(0, c15_high, width=ws, bottom=c15_clean + c15_mod, color=C_R_HIGH, edgecolor=E_R_HIGH, lw=0.72, label="\u226575", zorder=3)

    p_cb = ax_d2.bar(1, c75_comb, width=ws, color=C_R_COMB, edgecolor=E_R_COMB, lw=0.72, hatch="///", label="<75 (combined)", zorder=3)
    ax_d2.bar(1, c75_high, width=ws, bottom=c75_comb, color=C_R_HIGH, edgecolor=E_R_HIGH, lw=0.72, zorder=3)

    ax_d2.text(0, c15_clean / 2, f"{c15_clean:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#234220")
    ax_d2.text(0, c15_clean + c15_mod / 2, f"{c15_mod:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#694105")
    ax_d2.text(0, c15_clean + c15_mod + c15_high / 2, f"{c15_high:.1f}%", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#6B1515")

    ax_d2.text(1, c75_comb / 2, f"{c75_comb:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#253E54", path_effects=halo, zorder=5)
    ax_d2.text(1, c75_comb + c75_high / 2, f"{c75_high:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#6B1515")

    ax_d2.set_xticks([0, 1])
    ax_d2.set_xticklabels(["ST\n($C_0$ = 15)", "ST\n($C_0$ = 75)"], fontsize=7.4, linespacing=1.16)
    ax_d2.set_xlim(-0.58, 1.58)
    ax_d2.set_ylim(0, 105)
    ax_d2.set_yticks([0, 25, 50, 75, 100])
    ax_d2.set_ylabel("Share of AF H \u2212 D (%)", fontsize=8.1, labelpad=2.5, color="#111111")

    leg_d = ax_d2.legend(
        handles=[p_cl, p_md, p_hi, p_cb],
        title="Observed daily PM$_{2.5}$ ($\\mathrm{\\mu g/m^3}$)",
        title_fontsize=7.3,
        loc="lower center", bbox_to_anchor=(0.35, 1.015),
        ncol=2, frameon=False, fontsize=7.2,
        handlelength=1.35, handleheight=0.95, handletextpad=0.32, columnspacing=0.65, labelspacing=0.28,
    )
    leg_d.get_title().set_fontweight("bold")
    leg_d.get_title().set_color("#222222")

    pa, pb = ax_a.get_position(), ax_b.get_position()
    pc = ax_c.get_position()
    pd1, pd2 = ax_d1.get_position(), ax_d2.get_position()

    y_top_lbl = pa.y0 - 0.068
    fig.text(0.5 * (pa.x0 + pa.x1), y_top_lbl, "(a)", fontsize=9.6, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pb.x0 + pb.x1), y_top_lbl, "(b)", fontsize=9.6, fontweight="bold", ha="center", va="top", color="#111111")

    y_bot_lbl = pc.y0 - 0.076
    fig.text(0.5 * (pc.x0 + pc.x1), y_bot_lbl, "(c)", fontsize=9.6, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pd1.x0 + pd2.x1), y_bot_lbl, "(d)", fontsize=9.6, fontweight="bold", ha="center", va="top", color="#111111")

    pt_rel_handle = Line2D(
        [], [], linestyle="none", marker="o", markersize=5.6,
        markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.65
    )
    leg = fig.legend(
        handles=[b_h, b_d, b_diff, pt_rel_handle],
        labels=[
            "Hourly-to-daily (H)",
            "Direct daily (D)",
            "Pathway difference (H \u2212 D)",
            "Relative difference, (H \u2212 D)/D",
        ],
        loc="lower center", bbox_to_anchor=(0.50, -0.008), ncol=4, frameon=False,
        fontsize=7.6, handlelength=1.7, handleheight=0.98, handletextpad=0.40, columnspacing=1.10,
    )
    leg.get_texts()[2].set_color(PURPLE_AX)
    leg.get_texts()[2].set_fontweight("bold")
    leg.get_texts()[3].set_color(TEAL_AX)
    leg.get_texts()[3].set_fontweight("bold")

    out_png = os.path.join(FIG_DIR, "Fig8_v3.png")
    out_pdf = os.path.join(FIG_DIR, "Fig8_v3.pdf")
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)

    im = Image.open(out_png)
    tight_w_in = im.size[0] / 600.0
    scale_to_17cm = (17.0 / 2.54) / tight_w_in
    print(f"Fig8_v3 PNG: {im.size[0]}x{im.size[1]} px ({tight_w_in:.3f} in wide) | 17cm scale factor = {scale_to_17cm:.4f}x")
    print(f"  -> 7.1 pt min text prints at {7.1 * scale_to_17cm:.2f} pt | 7.4 pt math subscript prints at {7.4 * 0.76 * scale_to_17cm:.2f} pt!")

    w_17 = int(round(17.0 / 2.54 * 150))
    h_17 = int(round(im.size[1] * (w_17 / im.size[0])))
    prev_p = os.path.join(FIG_DIR, "Fig8_v3_17cm_preview.png")
    im.resize((w_17, h_17), Image.Resampling.LANCZOS).save(prev_p)
    print(f"Saved 17-cm preview: {prev_p} ({w_17}x{h_17} px)")


if __name__ == "__main__":
    main()
