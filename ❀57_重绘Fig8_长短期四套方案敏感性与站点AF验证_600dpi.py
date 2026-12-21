#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀57_重绘Fig8_长短期四套方案敏感性与站点AF验证_600dpi.py
按审核通过的四面板 2×2 方案与全部统计口径绘制正文 Fig. 8 (Fig8_v2.png / Fig8_v2.pdf, 600 DPI)：
- (a) 长期方案与阈值敏感性双轴图 (China-PAR C0=0, China-PAR C0=5 [主方案加粗], WHO AQG C0=5；折线保留两位小数)
- (b) 短期方案与阈值敏感性双轴图 (Liu 2019 C0=0, Liu 2019 C0=15 [主方案加粗], Chen 2017 C0=15, Liu 2019 C0=75；折线保留两位小数)
- (c) 2025 年 1–12 月短期主方案 (Suite 3, C0=15) 逐月归因死亡 H vs D 并列柱状图
- (d) 站点观测基准 AF 检验左右双子图 (左：AF 相对偏差 % 及 1,000 次整站配对 Bootstrap 95% 区间；右：累积 AF H−D 浓度分组贡献占比)
全程只读 EP_GBD2023_4Suite_Final_Report.json，保留历史原图不覆盖。
"""
import json, os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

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
    "axes.linewidth": 0.95,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.top": False,
    "ytick.right": False,
})

C_HOURLY, E_HOURLY = "#B9DCF2", "#4A86B8"
C_DIRECT, E_DIRECT = "#F4C2CE", "#C76D82"
C_DIFF, E_DIFF = "#D5C6E8", "#6A4C9C"
PURPLE_AX = "#5E3C99"
TEAL_AX = "#0F766E"


def style_clean_ax(ax, fs_tick=10.8):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.tick_params(axis="both", top=False, right=False, labelsize=fs_tick, length=3.6, width=0.90, colors="#111111")


def fmt_signed_pct(val, nd=2):
    sign = "+" if val >= 0 else "\u2212"
    return f"{sign}{abs(val):.{nd}f}%"


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(OUT_ROOT, "EP_GBD2023_4Suite_Final_Report.json"), "r", encoding="utf-8") as f:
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

    fig = plt.figure(figsize=(12.0, 8.65), dpi=600)
    fig.patch.set_facecolor("white")

    gs_top = gridspec.GridSpec(1, 2, left=0.074, right=0.945, top=0.955, bottom=0.585, width_ratios=[0.92, 1.08], wspace=0.36)
    gs_bot = gridspec.GridSpec(1, 2, left=0.074, right=0.962, top=0.455, bottom=0.125, width_ratios=[0.95, 1.15], wspace=0.25)

    # (a) Long-term ERF suites & threshold sensitivity
    ax_a = fig.add_subplot(gs_top[0, 0])
    style_clean_ax(ax_a, fs_tick=10.8)
    lt_keys = ["s1_c0_0", "s1_c0_5", "s2_c0_5"]
    lt_xlabels = [
        "China-PAR\n($C_0 = 0$)",
        "China-PAR\n(" + r"$\mathbf{C_0 = 5}$" + ")",
        "WHO AQG\n($C_0 = 5$)",
    ]

    lt_diffs = [lt_sec[k]["mid"]["domain_H_minus_D"] for k in lt_keys]
    lt_rels = [lt_sec[k]["mid"]["rel_diff_pct"] for k in lt_keys]
    lt_err_lo = [lt_diffs[i] - lt_sec[lt_keys[i]]["low"]["domain_H_minus_D"] for i in range(3)]
    lt_err_hi = [lt_sec[lt_keys[i]]["high"]["domain_H_minus_D"] - lt_diffs[i] for i in range(3)]

    xa = np.arange(3)
    wa = 0.44
    b_diff = ax_a.bar(
        xa, lt_diffs, width=wa, color=C_DIFF, edgecolor=E_DIFF, lw=0.95,
        yerr=[lt_err_lo, lt_err_hi], error_kw=dict(ecolor=PURPLE_AX, lw=1.05, capsize=3.2, capthick=0.95), zorder=3
    )
    for i, (ad, hi_e) in enumerate(zip(lt_diffs, lt_err_hi)):
        ax_a.text(xa[i], ad + hi_e + 700, f"+{ad:,.0f}", ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=PURPLE_AX)

    ax_a.spines["left"].set_color(PURPLE_AX)
    ax_a.spines["left"].set_linewidth(1.20)
    ax_a.tick_params(axis="y", colors=PURPLE_AX, labelsize=10.8, width=1.05)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(lt_xlabels, fontsize=10.6)
    ax_a.get_xticklabels()[1].set_fontweight("bold")
    ax_a.set_xlim(-0.55, 2.55)
    ax_a.set_ylim(0, 31000)
    ax_a.set_yticks([0, 10000, 20000, 30000])
    ax_a.set_yticklabels(["0", "10,000", "20,000", "30,000"])
    ax_a.set_ylabel("Long-term H \u2212 D (deaths)", fontsize=11.8, color=PURPLE_AX, fontweight="bold", labelpad=4)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.spines["right"].set_color(TEAL_AX)
    ax_a2.spines["right"].set_linewidth(1.20)
    ax_a2.tick_params(axis="y", top=False, right=True, labelsize=10.8, colors=TEAL_AX, length=3.6, width=1.05)
    l_rel, = ax_a2.plot(xa, lt_rels, color=TEAL_AX, marker="o", markersize=6.8, lw=2.1, zorder=6)
    for i, rp in enumerate(lt_rels):
        ax_a2.text(
            xa[i], rp - 0.58, f"+{rp:.2f}%", ha="center", va="top", fontsize=10.3, fontweight="bold", color=TEAL_AX,
            bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="none", alpha=0.82), zorder=7
        )
    ax_a2.set_ylim(0, 8.2)
    ax_a2.set_yticks([0, 2, 4, 6, 8])
    ax_a2.set_ylabel("Relative difference (%)", fontsize=11.8, color=TEAL_AX, fontweight="bold", labelpad=5)

    # (b) Short-term ERF suites & threshold sensitivity (lag 0-1)
    ax_b = fig.add_subplot(gs_top[0, 1])
    style_clean_ax(ax_b, fs_tick=10.8)
    st_keys = ["s3_c0_0", "s3_c0_15", "s4_c0_15", "s3_c0_75"]
    st_xlabels = [
        "Liu 2019\n($C_0 = 0$)",
        "Liu 2019\n(" + r"$\mathbf{C_0 = 15}$" + ")",
        "Chen 2017\n($C_0 = 15$)",
        "Liu 2019\n($C_0 = 75$)",
    ]

    st_diffs = [st_sec[k]["mid"]["domain_H_minus_D"] for k in st_keys]
    st_rels = [st_sec[k]["mid"]["rel_diff_pct"] for k in st_keys]
    st_err_lo = [st_diffs[i] - st_sec[st_keys[i]]["low"]["domain_H_minus_D"] for i in range(4)]
    st_err_hi = [st_sec[st_keys[i]]["high"]["domain_H_minus_D"] - st_diffs[i] for i in range(4)]

    xb = np.arange(4)
    wb = 0.44
    ax_b.bar(
        xb, st_diffs, width=wb, color=C_DIFF, edgecolor=E_DIFF, lw=0.95,
        yerr=[st_err_lo, st_err_hi], error_kw=dict(ecolor=PURPLE_AX, lw=1.05, capsize=3.2, capthick=0.95), zorder=3
    )
    for i, (ad, hi_e) in enumerate(zip(st_diffs, st_err_hi)):
        y_off = 42 if i < 3 else 55
        ax_b.text(xb[i], ad + hi_e + y_off, f"+{ad:,.0f}", ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=PURPLE_AX)

    ax_b.spines["left"].set_color(PURPLE_AX)
    ax_b.spines["left"].set_linewidth(1.20)
    ax_b.tick_params(axis="y", colors=PURPLE_AX, labelsize=10.8, width=1.05)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(st_xlabels, fontsize=10.4)
    ax_b.get_xticklabels()[1].set_fontweight("bold")
    ax_b.set_xlim(-0.56, 3.56)
    ax_b.set_ylim(0, 1750)
    ax_b.set_yticks([0, 500, 1000, 1500])
    ax_b.set_yticklabels(["0", "500", "1,000", "1,500"])
    ax_b.set_ylabel("Short-term H \u2212 D (deaths)", fontsize=11.8, color=PURPLE_AX, fontweight="bold", labelpad=4)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.spines["right"].set_color(TEAL_AX)
    ax_b2.spines["right"].set_linewidth(1.20)
    ax_b2.tick_params(axis="y", top=False, right=True, labelsize=10.8, colors=TEAL_AX, length=3.6, width=1.05)
    ax_b2.plot(xb, st_rels, color=TEAL_AX, marker="o", markersize=6.8, lw=2.1, zorder=6)
    b_rel_cfg = [
        (0.0, 1.05, "bottom", True),
        (0.0, -1.35, "top", True),
        (0.0, -2.05, "top", True),
        (-0.08, 1.05, "bottom", False),
    ]
    for i, (rp, (dx, dy, va_m, use_bg)) in enumerate(zip(st_rels, b_rel_cfg)):
        ax_b2.text(
            xb[i] + dx, rp + dy, f"+{rp:.2f}%", ha="center", va=va_m, fontsize=10.2, fontweight="bold", color=TEAL_AX,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82) if use_bg else None, zorder=7
        )
    ax_b2.set_ylim(0, 21.0)
    ax_b2.set_yticks([0, 5, 10, 15, 20])
    ax_b2.set_ylabel("Relative difference (%)", fontsize=11.8, color=TEAL_AX, fontweight="bold", labelpad=5)

    # (c) Monthly short-term attributable deaths (Suite 3, C0 = 15)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    style_clean_ax(ax_c, fs_tick=10.3)
    xm = np.arange(12)
    wm = 0.36
    b_h = ax_c.bar(xm - wm / 2, mon_h, width=wm, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.85, zorder=3)
    b_d = ax_c.bar(xm + wm / 2, mon_d, width=wm, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.85, zorder=3)
    mon_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(mon_labels, fontsize=10.1)
    ax_c.set_xlim(-0.62, 11.62)
    ax_c.set_ylim(0, 4200)
    ax_c.set_yticks([0, 1000, 2000, 3000, 4000])
    ax_c.set_yticklabels(["0", "1,000", "2,000", "3,000", "4,000"])
    ax_c.set_ylabel("Monthly short-term deaths", fontsize=11.8, labelpad=4, color="#111111")
    ax_c.set_xlabel(r"Month in 2025 (Suite 3, $C_0 = 15$ $\mathrm{\mu g/m^3}$)", fontsize=11.4, labelpad=5, color="#111111")

    # (d) Station observation AF benchmark
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0, 1], width_ratios=[1.22, 0.92], wspace=0.38)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    style_clean_ax(ax_d1, fs_tick=10.4)
    lt40_af = st44["LongTerm_Suite1_Annual_AF"]["FullYear_40_Stations_ge300d"]
    st15_af = st44["ShortTerm_Suite3_Lag01_SumAF"]["C0_15"]["af"]
    st75_af = st44["ShortTerm_Suite3_Lag01_SumAF"]["C0_75"]["af"]

    h_af_bias = [lt40_af["H_vs_Obs_rel_pct"], st15_af["H_vs_Obs_pct"], st75_af["H_vs_Obs_pct"]]
    d_af_bias = [lt40_af["D_vs_Obs_rel_pct"], st15_af["D_vs_Obs_pct"], st75_af["D_vs_Obs_pct"]]
    h_af_ci = [lt40_af["H_vs_Obs_rel_CI95"], st15_af["H_vs_Obs_pct_CI95"], st75_af["H_vs_Obs_pct_CI95"]]
    d_af_ci = [lt40_af["D_vs_Obs_rel_CI95"], st15_af["D_vs_Obs_pct_CI95"], st75_af["D_vs_Obs_pct_CI95"]]

    h_err = [[h_af_bias[i] - h_af_ci[i][0] for i in range(3)], [h_af_ci[i][1] - h_af_bias[i] for i in range(3)]]
    d_err = [[d_af_bias[i] - d_af_ci[i][0] for i in range(3)], [d_af_ci[i][1] - d_af_bias[i] for i in range(3)]]

    xd = np.arange(3)
    wd = 0.34
    ax_d1.axhline(0.0, color="#555555", lw=0.90, ls="--", zorder=2)
    ax_d1.bar(xd - wd / 2, h_af_bias, width=wd, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.88,
              yerr=h_err, error_kw=dict(ecolor="#222222", lw=0.95, capsize=2.6, capthick=0.88), zorder=3)
    ax_d1.bar(xd + wd / 2, d_af_bias, width=wd, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.88,
              yerr=d_err, error_kw=dict(ecolor="#222222", lw=0.95, capsize=2.6, capthick=0.88), zorder=3)

    ax_d1.text(xd[0] - wd / 2 - 0.05, h_af_ci[0][1] + 1.8, fmt_signed_pct(h_af_bias[0], 2),
               ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1F4E79")
    ax_d1.text(xd[0] + wd / 2 + 0.06, d_af_ci[0][0] - 2.0, fmt_signed_pct(d_af_bias[0], 2),
               ha="center", va="top", fontsize=9.5, fontweight="bold", color="#9E3B52")
    ax_d1.text(xd[1] - wd / 2 - 0.03, h_af_ci[1][1] + 1.8, fmt_signed_pct(h_af_bias[1], 2),
               ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1F4E79")
    ax_d1.text(xd[1] + wd / 2 + 0.05, d_af_ci[1][0] - 2.0, fmt_signed_pct(d_af_bias[1], 2),
               ha="center", va="top", fontsize=9.5, fontweight="bold", color="#9E3B52")
    ax_d1.text(xd[2] - wd / 2 - 0.07, h_af_ci[2][0] - 1.8, fmt_signed_pct(h_af_bias[2], 2),
               ha="center", va="top", fontsize=9.3, fontweight="bold", color="#1F4E79")
    ax_d1.text(xd[2] + wd / 2 + 0.08, d_af_ci[2][0] - 4.2, fmt_signed_pct(d_af_bias[2], 2),
               ha="center", va="top", fontsize=9.3, fontweight="bold", color="#9E3B52")

    ax_d1.set_xticks(xd)
    ax_d1.set_xticklabels(["LT\n($C_0 = 5$)", "ST\n($C_0 = 15$)", "ST\n($C_0 = 75$)"], fontsize=10.2)
    ax_d1.set_xlim(-0.58, 2.65)
    ax_d1.set_ylim(-71, 18)
    ax_d1.set_yticks([-60, -40, -20, 0, 15])
    ax_d1.set_ylabel("AF bias vs. observations (%)", fontsize=11.6, labelpad=3, color="#111111")

    style_clean_ax(ax_d2, fs_tick=10.4)
    r15 = st15_af["regimes"]
    r75 = st75_af["regimes"]
    s_clean = [r15["Clean (<35)"]["share_pct"], 0.0]
    s_mod = [r15["Moderate (35-75)"]["share_pct"], r75["Clean_Mod (<75)"]["share_pct"]]
    s_high = [r15["High (>=75)"]["share_pct"], r75["High (>=75)"]["share_pct"]]

    C_R_CLEAN, E_R_CLEAN = "#D7E6D5", "#5E8B5A"
    C_R_MOD, E_R_MOD = "#FCE0B0", "#C68628"
    C_R_HIGH, E_R_HIGH = "#EEB8B8", "#A63636"

    xs = np.arange(2)
    ws = 0.48
    p_cl = ax_d2.bar(xs, s_clean, width=ws, color=C_R_CLEAN, edgecolor=E_R_CLEAN, lw=0.88, label="<35", zorder=3)
    p_md = ax_d2.bar(xs, s_mod, width=ws, bottom=s_clean, color=C_R_MOD, edgecolor=E_R_MOD, lw=0.88, label="35\u201375", zorder=3)
    p_hi = ax_d2.bar(xs, s_high, width=ws, bottom=np.array(s_clean) + np.array(s_mod),
                     color=C_R_HIGH, edgecolor=E_R_HIGH, lw=0.88, label="\u226575", zorder=3)

    ax_d2.text(0, s_clean[0] / 2, f"{s_clean[0]:.1f}%", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#234220")
    ax_d2.text(0, s_clean[0] + s_mod[0] / 2, f"{s_mod[0]:.1f}%", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#694105")
    ax_d2.text(0, s_clean[0] + s_mod[0] + s_high[0] / 2, f"{s_high[0]:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#6B1515")

    ax_d2.text(1, s_mod[1] / 2, f"<75:\n{s_mod[1]:.1f}%", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#694105")
    ax_d2.text(1, s_mod[1] + s_high[1] / 2, f"{s_high[1]:.1f}%", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#6B1515")

    ax_d2.set_xticks(xs)
    ax_d2.set_xticklabels(["ST\n($C_0 = 15$)", "ST\n($C_0 = 75$)"], fontsize=10.2)
    ax_d2.set_xlim(-0.56, 1.56)
    ax_d2.set_ylim(0, 105)
    ax_d2.set_yticks([0, 25, 50, 75, 100])
    ax_d2.set_ylabel("Share of AF H \u2212 D (%)", fontsize=11.6, labelpad=3, color="#111111")

    leg_d = ax_d2.legend(
        handles=[p_cl, p_md, p_hi],
        title=r"Daily $\mathrm{PM_{2.5}}$ ($\mathrm{\mu g/m^3}$)",
        title_fontsize=9.8,
        loc="lower center", bbox_to_anchor=(0.45, 1.005),
        ncol=3, frameon=False, fontsize=9.6,
        handlelength=1.45, handleheight=1.05, handletextpad=0.32, columnspacing=0.65,
    )
    leg_d.get_title().set_fontweight("bold")
    leg_d.get_title().set_color("#222222")

    pa, pb = ax_a.get_position(), ax_b.get_position()
    pc = ax_c.get_position()
    pd1, pd2 = ax_d1.get_position(), ax_d2.get_position()

    y_top_lbl = pa.y0 - 0.068
    fig.text(0.5 * (pa.x0 + pa.x1), y_top_lbl, "(a)", fontsize=14.0, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pb.x0 + pb.x1), y_top_lbl, "(b)", fontsize=14.0, fontweight="bold", ha="center", va="top", color="#111111")

    y_bot_lbl = pc.y0 - 0.068
    fig.text(0.5 * (pc.x0 + pc.x1), y_bot_lbl, "(c)", fontsize=14.0, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pd1.x0 + pd2.x1), y_bot_lbl, "(d)", fontsize=14.0, fontweight="bold", ha="center", va="top", color="#111111")

    leg = fig.legend(
        handles=[b_h, b_d, b_diff, l_rel],
        labels=[
            "Hourly-to-daily (H)",
            "Direct daily (D)",
            "Pathway difference (H \u2212 D)",
            "Relative difference, (H \u2212 D)/D",
        ],
        loc="lower center", bbox_to_anchor=(0.50, 0.002), ncol=4, frameon=False,
        fontsize=11.3, handlelength=2.1, handleheight=1.08, handletextpad=0.50, columnspacing=1.55,
    )
    leg.get_texts()[2].set_color(PURPLE_AX)
    leg.get_texts()[2].set_fontweight("bold")
    leg.get_texts()[3].set_color(TEAL_AX)
    leg.get_texts()[3].set_fontweight("bold")

    out_png = os.path.join(FIG_DIR, "Fig8_v2.png")
    out_pdf = os.path.join(FIG_DIR, "Fig8_v2.pdf")
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.07, facecolor="white")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.07, facecolor="white")
    plt.close(fig)
    print(f"Fig8_v2 渲染完成: PNG={os.path.getsize(out_png):,} B | PDF={os.path.getsize(out_pdf):,} B")


if __name__ == "__main__":
    main()
