# -*- coding: utf-8 -*-
"""
43c. 按 Environmental Pollution 期刊规范重绘正文 Fig. 4（纯三线全年日均 + 冬季重污染放大子窗，600 DPI）
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle, ConnectionPatch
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

C_OBS = "#111111"
C_HOURLY = "#005AB5"
C_DIRECT = "#E6550D"

fig, ax = plt.subplots(figsize=(10.0, 4.6), dpi=600)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# 主图：纯三条逐日 44 站均值线（无多余灰线）
l1, = ax.plot(df["date"], df["obs_mean"], color=C_OBS, lw=1.05, zorder=3, label="Observed")
l2, = ax.plot(df["date"], df["hourly_agg_mean"], color=C_HOURLY, lw=1.15, zorder=4, label="Hourly-to-daily")
l3, = ax.plot(df["date"], df["direct_daily_mean"], color=C_DIRECT, lw=1.05, ls="--", zorder=5, label="Direct daily")

# GB 3095-2012 二级限值 (75 ug/m3)
ax.axhline(75.0, color="#666666", lw=0.95, ls=":", zorder=2)
ax.text(
    pd.Timestamp("2025-02-04"), 77.2,
    r"GB 3095-2012 Class II (75 $\mathrm{\mu g/m^3}$)",
    fontsize=10.5, color="#333333", ha="left", va="bottom"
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
    fontsize=12.5,
    handlelength=2.4,
    handletextpad=0.5,
    columnspacing=2.4,
)

# 冬季重污染过程高亮框 (Dec 15-24)
z_start = pd.Timestamp("2025-12-15")
z_end = pd.Timestamp("2025-12-24")
rect = Rectangle(
    (mdates.date2num(z_start), 18),
    mdates.date2num(z_end) - mdates.date2num(z_start),
    82,
    facecolor="#FFF7EC",
    edgecolor="#555555",
    linewidth=0.85,
    linestyle="--",
    alpha=0.85,
    zorder=1,
)
ax.add_patch(rect)

# 局部放大子窗 (Inset)
axins = ax.inset_axes([0.42, 0.43, 0.41, 0.50])
axins.set_facecolor("white")

sub = df[(df["date"] >= z_start) & (df["date"] <= z_end)].copy()
axins.plot(sub["date"], sub["obs_mean"], color=C_OBS, lw=1.55, marker="o", ms=4.2, mfc="white", mew=1.2, zorder=4)
axins.plot(sub["date"], sub["hourly_agg_mean"], color=C_HOURLY, lw=1.65, marker="s", ms=4.0, zorder=5)
axins.plot(sub["date"], sub["direct_daily_mean"], color=C_DIRECT, lw=1.50, ls="--", marker="^", ms=4.4, zorder=6)
axins.axhline(75.0, color="#666666", lw=0.85, ls=":", zorder=2)

dec20 = sub[sub["date"] == "2025-12-20"].iloc[0]
axins.annotate(
    "",
    xy=(pd.Timestamp("2025-12-20"), dec20["hourly_agg_mean"]),
    xytext=(pd.Timestamp("2025-12-20"), dec20["direct_daily_mean"]),
    arrowprops=dict(arrowstyle="<->", color="#333333", lw=0.8),
    zorder=7,
)
axins.text(
    pd.Timestamp("2025-12-15 00:00"), 106.5,
    "Winter haze episode (Dec 15–24)",
    fontsize=10.2, fontweight="bold", color="#222222", ha="left", va="top"
)

axins.set_xlim(pd.Timestamp("2025-12-14 16:00"), pd.Timestamp("2025-12-24 08:00"))
axins.set_ylim(15, 111)
axins.set_yticks([25, 50, 75, 100])
axins.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[15, 17, 19, 21, 23]))
axins.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
axins.tick_params(axis="both", labelsize=9.5, pad=3, length=3.2)

for sp in axins.spines.values():
    sp.set_color("#333333")
    sp.set_linewidth(0.85)

con1 = ConnectionPatch(
    xyA=(1.0, 1.0), coordsA=axins.transAxes,
    xyB=(mdates.date2num(z_start), 100), coordsB=ax.transData,
    color="#555555", lw=0.75, ls="--", zorder=2
)
con2 = ConnectionPatch(
    xyA=(1.0, 0.0), coordsA=axins.transAxes,
    xyB=(mdates.date2num(z_start), 18), coordsB=ax.transData,
    color="#555555", lw=0.75, ls="--", zorder=2
)
fig.add_artist(con1)
fig.add_artist(con2)

for spine in ax.spines.values():
    spine.set_color("#000000")
    spine.set_linewidth(1.0)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
plt.close(fig)
print(f"Saved 600 DPI Fig. 4 to: {OUT_PATH}")
