# -*- coding: utf-8 -*-
"""
43c. 按 Environmental Pollution 期刊规范重绘正文 Fig. 4（单面板，600 DPI，Times New Roman）
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
})

matched_font = font_manager.findfont(font_manager.FontProperties(family="serif"))
print(f"Matched serif font: {matched_font}")

CSV_PATH = "/home/wangzonghan/1/EP_Fig1_Fig4_Stats/EP_44Stations_Daily_TimeSeries_2025.csv"
OUT_PATH = "/home/wangzonghan/1/EP_Figures/Fig4.png"

df = pd.read_csv(CSV_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

C_OBS = "#000000"
C_HOURLY = "#005AB5"
C_DIRECT = "#C43E2F"

fig, ax = plt.subplots(figsize=(9.6, 4.3), dpi=600)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# 逐日 44 站均值细线（三线同口径，无差异平滑）
ax.plot(df["date"], df["obs_mean"], color=C_OBS, lw=0.70, alpha=0.26, zorder=2)
ax.plot(df["date"], df["direct_daily_mean"], color=C_DIRECT, lw=0.70, alpha=0.30, zorder=3)
ax.plot(df["date"], df["hourly_agg_mean"], color=C_HOURLY, lw=0.72, alpha=0.32, zorder=4)

# 7 日居中滑动平均粗线（三线采用完全一致的 7d 窗口）
l1, = ax.plot(df["date"], df["obs_roll7"], color=C_OBS, lw=1.75, zorder=5, label="Observed")
l2, = ax.plot(df["date"], df["hourly_agg_roll7"], color=C_HOURLY, lw=1.75, zorder=7, label="Hourly-to-daily")
l3, = ax.plot(df["date"], df["direct_daily_roll7"], color=C_DIRECT, lw=1.60, ls="--", zorder=6, label="Direct daily")

# GB 3095-2012 二级日均限值（75 ug/m3）
ax.axhline(75.0, color="#555555", lw=1.0, ls=(0, (5, 3)), zorder=4)
ax.text(
    pd.Timestamp("2025-07-02"), 77.2,
    r"GB 3095-2012 Class II (75 $\mathrm{\mu g/m^3}$)",
    fontsize=11.0, color="#333333", ha="center", va="bottom"
)

ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
ax.set_ylim(0, 112)
ax.set_yticks([0, 25, 50, 75, 100])
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

ax.set_xlabel("Month (2025)", fontsize=13.0, labelpad=6)
ax.set_ylabel(r"Daily $\mathrm{PM_{2.5}}$ ($\mathrm{\mu g/m^3}$)", fontsize=13.0, labelpad=6)
ax.tick_params(axis="both", labelsize=11.5, pad=5)

ax.legend(
    handles=[l1, l2, l3],
    loc="lower center",
    bbox_to_anchor=(0.50, 1.015),
    ncol=3,
    frameon=False,
    fontsize=12.0,
    handlelength=2.4,
    handletextpad=0.5,
    columnspacing=2.2,
)

for spine in ax.spines.values():
    spine.set_color("#000000")
    spine.set_linewidth(1.0)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
plt.close(fig)
print(f"Saved 600 DPI Fig. 4 to: {OUT_PATH}")
