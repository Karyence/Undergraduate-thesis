# -*- coding: utf-8 -*-
"""
43f. 按与 Fig. 5 统一的 EP 顶刊视觉语言绘制正文 Fig. 6（§3.3 2025 逐月与分省短期归因死亡负担 HIA，600 DPI）
"""
import os
import numpy as np
import pandas as pd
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
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
})

MON_CSV = "/home/wangzonghan/1/EP_HIA_Results/EP_Mortality_HIA_Monthly_TimeSeries.csv"
PROV_CSV = "/home/wangzonghan/1/EP_HIA_Results/EP_Mortality_HIA_Provincial_Summary.csv"
OUT_PATH = "/home/wangzonghan/1/EP_Figures/Fig6.png"

df_m = pd.read_csv(MON_CSV)
df_m = df_m[(df_m["ERF_Model"] == "Liu_2019_AllCause") & (df_m["Threshold"] == "WHO_15")].sort_values("Month")

df_p = pd.read_csv(PROV_CSV)
df_p = df_p[
    (df_p["ERF_Model"] == "Liu_2019_AllCause")
    & (df_p["Threshold"] == "WHO_15")
    & (~df_p["Province_EN"].str.contains("Other", case=False, na=False))
].sort_values("Annual_Diff_Deaths", ascending=True).reset_index(drop=True)

C_HOURLY = "#B9DCF2"
E_HOURLY = "#4A86B8"
C_DIRECT = "#F4C2CE"
E_DIRECT = "#C76D82"
C_DIFF   = "#9EC5DF"
E_DIFF   = "#34699A"

def style_clean_ax(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", labelsize=11.4, colors="#111111")

fig = plt.figure(figsize=(10.8, 5.1), dpi=600)
fig.patch.set_facecolor("white")

gs = gridspec.GridSpec(1, 2, width_ratios=[1.32, 1.0], wspace=0.32, left=0.085, right=0.955, top=0.935, bottom=0.265)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

# ── Panel (a): 2025 Monthly Attributable Deaths (WHO 15 ug/m3) ──
style_clean_ax(ax_a)
months = df_m["Month"].values
x_m = np.arange(len(months))
w = 0.37

b1 = ax_a.bar(x_m - w/2, df_m["Hourly_Deaths"].values, width=w, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.85, label="Hourly-to-daily", zorder=3)
b2 = ax_a.bar(x_m + w/2, df_m["Direct_Deaths"].values, width=w, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.85, label="Direct daily", zorder=3)

mon_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ax_a.set_xticks(x_m)
ax_a.set_xticklabels(mon_labels, fontsize=10.8)
ax_a.set_xlim(-0.65, 11.65)
ax_a.set_ylim(0, 5000)
ax_a.set_yticks([0, 1000, 2000, 3000, 4000, 5000])
ax_a.set_xlabel("Month (2025)", fontsize=12.5, labelpad=6)
ax_a.set_ylabel("Attributable deaths (cases/month)", fontsize=12.5, labelpad=6)
ax_a.text(0.50, -0.185, "(a)", transform=ax_a.transAxes, fontsize=13.0, fontweight="bold", ha="center", va="top")

# ── Panel (b): Provincial Underestimation with 95% UI Error Bars ──
style_clean_ax(ax_b)
y_p = np.arange(len(df_p))
vals = df_p["Annual_Diff_Deaths"].values
err_lo = vals - df_p["Annual_Diff_95UI_Low"].values
err_hi = df_p["Annual_Diff_95UI_High"].values - vals

b3 = ax_b.barh(
    y_p, vals, height=0.62, color=C_DIFF, edgecolor=E_DIFF, lw=0.85,
    xerr=[err_lo, err_hi], error_kw=dict(ecolor="#222222", lw=1.05, capsize=3.0, capthick=0.95),
    label="Underestimation (Hourly minus Direct, 95% UI)", zorder=3
)

for i, (v, hi) in enumerate(zip(vals, df_p["Annual_Diff_95UI_High"].values)):
    ax_b.text(hi + 12, y_p[i], f"{v:.0f}", va="center", ha="left", fontsize=10.4, fontweight="bold", color="#111111")

ax_b.set_yticks(y_p)
ax_b.set_yticklabels(df_p["Province_EN"].values, fontsize=11.4)
ax_b.set_xlim(0, 645)
ax_b.set_xticks([0, 150, 300, 450, 600])
ax_b.set_xlabel("Mortality difference: Hourly − Direct (cases)", fontsize=12.2, labelpad=6)
ax_b.text(0.50, -0.185, "(b)", transform=ax_b.transAxes, fontsize=13.0, fontweight="bold", ha="center", va="top")

# 淡灰虚线圆角外框（与 Fig. 5 一致）
box_all = FancyBboxPatch(
    (0.015, 0.088), 0.970, 0.880,
    boxstyle="round,pad=0.008,rounding_size=0.022",
    transform=fig.transFigure,
    facecolor="none", edgecolor="#AEB6BF", linewidth=1.05, linestyle="--", zorder=1
)
fig.patches.append(box_all)

fig.legend(
    handles=[b1, b2, b3],
    labels=["Hourly-to-daily", "Direct daily", "Difference: Hourly − Direct (95% UI)"],
    loc="lower center",
    bbox_to_anchor=(0.50, 0.005),
    ncol=3,
    frameon=False,
    fontsize=12.2,
    handlelength=1.9,
    handletextpad=0.55,
    columnspacing=2.2,
)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
plt.close(fig)
print(f"Saved 600 DPI Fig. 6 to: {OUT_PATH}")
