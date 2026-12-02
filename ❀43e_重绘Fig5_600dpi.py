# -*- coding: utf-8 -*-
"""
43e. 精修大字号版正文 Fig. 5（全图字号放大 ~22% 适配双栏印刷 + 统一单位 + 预留空间图拼接模块，600 DPI）
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.linewidth": 1.05,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.95,
    "ytick.major.width": 0.95,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
})

HIA_JSON = "/home/wangzonghan/1/EP_HIA_Results/EP_Mortality_HIA_Summary.json"
OUT_PATH = "/home/wangzonghan/1/EP_Figures/Fig5.png"

with open(HIA_JSON, "r", encoding="utf-8") as f:
    hia = json.load(f)

exp_chk = hia.get("exposure_calibration_check", {})
pwe_ann_h = float(exp_chk.get("annual_pwe_hourly_ugm3", 33.72))
pwe_ann_d = float(exp_chk.get("annual_pwe_direct_ugm3", 31.81))
pwe_win_h = float(exp_chk.get("winter_pwe_hourly_ugm3", 52.89))
pwe_win_d = float(exp_chk.get("winter_pwe_direct_ugm3", 49.94))
exc_day_h = float(exp_chk.get("exceed_days_per_person_hourly", 15.69))
exc_day_d = float(exp_chk.get("exceed_days_per_person_direct", 11.78))

C_HOURLY = "#B9DCF2"
E_HOURLY = "#4A86B8"
C_DIRECT = "#F4C2CE"
E_DIRECT = "#C76D82"

def style_clean_ax(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", labelsize=11.8, colors="#111111")

def draw_validation_tier(fig, subspec):
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=subspec, wspace=0.42)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_top[0, 2])
    w = 0.36

    # (a) Concentration-stratified RMSE
    style_clean_ax(ax_a)
    cats_a = ["Low\n(<35)", "Moderate\n(35–75)", "High\n(≥75)"]
    rmse_h = [6.55, 8.98, 21.72]
    rmse_d = [6.77, 9.63, 24.34]
    x_a = np.arange(len(cats_a))

    b1 = ax_a.bar(x_a - w/2, rmse_h, width=w, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, label="Hourly-to-daily", zorder=3)
    b2 = ax_a.bar(x_a + w/2, rmse_d, width=w, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, label="Direct daily", zorder=3)

    for i in range(len(cats_a)):
        ax_a.text(x_a[i] - w/2 - 0.03, rmse_h[i] + 0.5, f"{rmse_h[i]:.2f}", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#111111")
        ax_a.text(x_a[i] + w/2 + 0.03, rmse_d[i] + 0.5, f"{rmse_d[i]:.2f}", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#111111")

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(cats_a, fontsize=11.4)
    ax_a.set_ylim(0, 28.5)
    ax_a.set_yticks([0, 7, 14, 21, 28])
    ax_a.set_ylabel(r"RMSE ($\mathrm{\mu g/m^3}$)", fontsize=13.0, labelpad=5)
    ax_a.text(0.50, -0.26, "(a)", transform=ax_a.transAxes, fontsize=13.5, fontweight="bold", ha="center", va="top")

    # (b) Concentration-stratified Mean Error
    style_clean_ax(ax_b)
    me_h = [3.03, -1.26, -15.81]
    me_d = [2.88, -2.76, -18.06]
    x_b = np.arange(len(cats_a))

    ax_b.bar(x_b - w/2, me_h, width=w, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    ax_b.bar(x_b + w/2, me_d, width=w, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
    ax_b.axhline(0.0, color="#666666", lw=0.90, ls="--", zorder=2)

    for i in range(len(cats_a)):
        if me_h[i] >= 0:
            ax_b.text(x_b[i] - w/2 - 0.07, me_h[i] + 0.5, f"+{me_h[i]:.2f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#111111")
        else:
            ax_b.text(x_b[i] - w/2 - 0.06, me_h[i] - 0.7, f"{me_h[i]:.2f}", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#111111")
        if me_d[i] >= 0:
            ax_b.text(x_b[i] + w/2 + 0.07, me_d[i] + 0.5, f"+{me_d[i]:.2f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#111111")
        else:
            ax_b.text(x_b[i] + w/2 + 0.06, me_d[i] - 0.7, f"{me_d[i]:.2f}", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#111111")

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(cats_a, fontsize=11.4)
    ax_b.set_ylim(-23.5, 7.2)
    ax_b.set_yticks([-20, -10, 0, 5])
    ax_b.set_ylabel(r"Mean error ($\mathrm{\mu g/m^3}$)", fontsize=13.0, labelpad=5)
    ax_b.text(0.50, -0.26, "(b)", transform=ax_b.transAxes, fontsize=13.5, fontweight="bold", ha="center", va="top")

    # (c) Exceedance-day detection (POD, CSI, F1-score)
    style_clean_ax(ax_c)
    cats_c = ["POD", "CSI", "F1-score"]
    val_ch = [62.2, 55.5, 71.4]
    val_cd = [57.9, 52.7, 69.1]
    x_c = np.arange(len(cats_c))

    ax_c.bar(x_c - w/2, val_ch, width=w, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    ax_c.bar(x_c + w/2, val_cd, width=w, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)

    for i in range(len(cats_c)):
        ax_c.text(x_c[i] - w/2 - 0.03, val_ch[i] + 1.4, f"{val_ch[i]:.1f}", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#111111")
        ax_c.text(x_c[i] + w/2 + 0.03, val_cd[i] + 1.4, f"{val_cd[i]:.1f}", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#111111")

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(cats_c, fontsize=11.6)
    ax_c.set_ylim(0, 84)
    ax_c.set_yticks([0, 20, 40, 60, 80])
    ax_c.set_ylabel("Exceedance detection (%)", fontsize=13.0, labelpad=5)
    ax_c.text(0.50, -0.26, "(c)", transform=ax_c.transAxes, fontsize=13.5, fontweight="bold", ha="center", va="top")

    return b1, b2

def draw_exposure_tier(fig, subspec):
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=subspec, width_ratios=[1.45, 1.0], wspace=0.36)
    ax_d = fig.add_subplot(gs_bot[0, 0])
    ax_e = fig.add_subplot(gs_bot[0, 1])

    # (d) Regional Population-Weighted Exposure (PWE)
    style_clean_ax(ax_d)
    cats_d = ["Annual PWE", "Winter PWE"]
    val_dh = [pwe_ann_h, pwe_win_h]
    val_dd = [pwe_ann_d, pwe_win_d]
    x_d = np.arange(len(cats_d))
    w_d = 0.30

    ax_d.bar(x_d - w_d/2, val_dh, width=w_d, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    ax_d.bar(x_d + w_d/2, val_dd, width=w_d, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)

    for i in range(len(cats_d)):
        ax_d.text(x_d[i] - w_d/2, val_dh[i] + 1.1, f"{val_dh[i]:.2f}", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#111111")
        ax_d.text(x_d[i] + w_d/2, val_dd[i] + 1.1, f"{val_dd[i]:.2f}", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#111111")

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(cats_d, fontsize=12.2)
    ax_d.set_xlim(-0.55, 1.55)
    ax_d.set_ylim(0, 62)
    ax_d.set_yticks([0, 20, 40, 60])
    ax_d.set_ylabel(r"PWE ($\mathrm{\mu g/m^3}$)", fontsize=13.0, labelpad=5)
    ax_d.text(0.50, -0.17, "(d)", transform=ax_d.transAxes, fontsize=13.5, fontweight="bold", ha="center", va="top")

    # (e) Annual Exceedance Days per Resident
    style_clean_ax(ax_e)
    x_e = np.array([0.0])
    w_e = 0.30
    ax_e.bar(x_e - w_e/2, [exc_day_h], width=w_e, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    ax_e.bar(x_e + w_e/2, [exc_day_d], width=w_e, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)

    ax_e.text(-w_e/2, exc_day_h + 0.40, f"{exc_day_h:.2f}", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#111111")
    ax_e.text(w_e/2, exc_day_d + 0.40, f"{exc_day_d:.2f}", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#111111")

    ax_e.set_xticks([0.0])
    ax_e.set_xticklabels([r"Daily $\mathrm{PM_{2.5}} \geq 75\ \mathrm{\mu g/m^3}$"], fontsize=11.8)
    ax_e.set_xlim(-0.55, 0.55)
    ax_e.set_ylim(0, 19.5)
    ax_e.set_yticks([0, 5, 10, 15])
    ax_e.set_ylabel("Annual exceedance (days/person)", fontsize=13.0, labelpad=5)
    ax_e.text(0.50, -0.17, "(e)", transform=ax_e.transAxes, fontsize=13.5, fontweight="bold", ha="center", va="top")

fig = plt.figure(figsize=(10.6, 7.1), dpi=600)
fig.patch.set_facecolor("white")

outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.0], hspace=0.49, left=0.095, right=0.968, top=0.955, bottom=0.145)
b1, b2 = draw_validation_tier(fig, outer[0])
draw_exposure_tier(fig, outer[1])

box_top = FancyBboxPatch(
    (0.015, 0.502), 0.970, 0.476,
    boxstyle="round,pad=0.008,rounding_size=0.022",
    transform=fig.transFigure,
    facecolor="none", edgecolor="#AEB6BF", linewidth=1.05, linestyle="--", zorder=1
)
box_bot = FancyBboxPatch(
    (0.015, 0.072), 0.970, 0.408,
    boxstyle="round,pad=0.008,rounding_size=0.022",
    transform=fig.transFigure,
    facecolor="none", edgecolor="#AEB6BF", linewidth=1.05, linestyle="--", zorder=1
)
fig.patches.extend([box_top, box_bot])

fig.legend(
    handles=[b1, b2],
    labels=["Hourly-to-daily", "Direct daily"],
    loc="lower center",
    bbox_to_anchor=(0.50, 0.004),
    ncol=2,
    frameon=False,
    fontsize=14.0,
    handlelength=2.1,
    handletextpad=0.6,
    columnspacing=3.5,
)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
plt.close(fig)
print(f"Saved enlarged-font 600 DPI Fig. 5 to: {OUT_PATH}")
