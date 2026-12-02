# -*- coding: utf-8 -*-
"""
43c. 按 Environmental Pollution 期刊规范重绘正文 Fig. 4（方案 A：全年三线 + 两大典型污染过程放大，600 DPI）
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec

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
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
})

CSV_PATH = "/home/wangzonghan/1/EP_Fig1_Fig4_Stats/EP_44Stations_Daily_TimeSeries_2025.csv"
OUT_PATH = "/home/wangzonghan/1/EP_Figures/Fig4.png"

df = pd.read_csv(CSV_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

C_OBS = "#4D4D4D"
C_HOURLY = "#0072B2"
C_DIRECT = "#D62728"

fig = plt.figure(figsize=(10.2, 6.2), dpi=600)
fig.patch.set_facecolor("white")
gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.30, wspace=0.14)

ax_a = fig.add_subplot(gs[0, :])
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])

# Panel (a): 2025 全年 44 站逐日三线
l1, = ax_a.plot(df["date"], df["obs_mean"], color=C_OBS, lw=1.20, zorder=3, label="Observed")
l2, = ax_a.plot(df["date"], df["hourly_agg_mean"], color=C_HOURLY, lw=1.25, zorder=4, label="Hourly-to-daily")
l3, = ax_a.plot(df["date"], df["direct_daily_mean"], color=C_DIRECT, lw=1.15, ls="--", zorder=5, label="Direct daily")

w1_s, w1_e = pd.Timestamp("2025-11-10"), pd.Timestamp("2025-11-17")
w2_s, w2_e = pd.Timestamp("2025-12-16"), pd.Timestamp("2025-12-23")
ax_a.axvspan(w1_s, w1_e, facecolor="#CBD5E1", edgecolor="#475569", linestyle="--", linewidth=0.95, alpha=0.55, zorder=1)
ax_a.axvspan(w2_s, w2_e, facecolor="#CBD5E1", edgecolor="#475569", linestyle="--", linewidth=0.95, alpha=0.55, zorder=1)
ax_a.text(pd.Timestamp("2025-11-13 12:00"), 104, "(b)", fontsize=11.0, fontweight="bold", ha="center", va="top", color="#111111")
ax_a.text(pd.Timestamp("2025-12-19 12:00"), 104, "(c)", fontsize=11.0, fontweight="bold", ha="center", va="top", color="#111111")

ax_a.axhline(75.0, color="#666666", lw=0.95, ls=":", zorder=2)
ax_a.text(
    pd.Timestamp("2025-06-15"), 77.5,
    r"GB 3095-2012 Class II (75 $\mathrm{\mu g/m^3}$)",
    fontsize=10.8, color="#333333", ha="center", va="bottom"
)

ax_a.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
ax_a.set_ylim(0, 112)
ax_a.set_yticks([0, 25, 50, 75, 100])
ax_a.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax_a.set_ylabel(r"Daily $\mathrm{PM_{2.5}}$ ($\mathrm{\mu g/m^3}$)", fontsize=12.5, labelpad=6)
ax_a.tick_params(axis="both", labelsize=11.0, pad=4)
ax_a.text(0.012, 0.94, "(a)", transform=ax_a.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

ax_a.legend(
    handles=[l1, l2, l3],
    loc="lower center", bbox_to_anchor=(0.50, 1.03),
    ncol=3, frameon=False, fontsize=12.5,
    handlelength=2.6, handletextpad=0.5, columnspacing=2.4,
)

# Panel (b): Episode 1 (Nov 10-17, 2025)
sub1 = df[(df["date"] >= w1_s) & (df["date"] <= w1_e)].copy()
ax_b.plot(sub1["date"], sub1["obs_mean"], color=C_OBS, lw=2.0, zorder=3)
ax_b.plot(sub1["date"], sub1["hourly_agg_mean"], color=C_HOURLY, lw=2.1, zorder=4)
ax_b.plot(sub1["date"], sub1["direct_daily_mean"], color=C_DIRECT, lw=2.0, ls="--", zorder=5)
ax_b.fill_between(
    sub1["date"], sub1["direct_daily_mean"], sub1["hourly_agg_mean"],
    where=(sub1["hourly_agg_mean"] >= sub1["direct_daily_mean"]),
    color="#0072B2", alpha=0.10, interpolate=True, zorder=2
)
ax_b.axhline(75.0, color="#666666", lw=0.90, ls=":", zorder=2)

ax_b.set_xlim(pd.Timestamp("2025-11-09 18:00"), pd.Timestamp("2025-11-17 06:00"))
ax_b.set_ylim(10, 88)
ax_b.set_yticks([20, 40, 60, 80])
ax_b.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[10, 12, 14, 16]))
ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax_b.set_ylabel(r"Daily $\mathrm{PM_{2.5}}$ ($\mathrm{\mu g/m^3}$)", fontsize=12.5, labelpad=6)
ax_b.set_xlabel("Episode 1: Nov 10–17, 2025", fontsize=12.0, labelpad=5)
ax_b.tick_params(axis="both", labelsize=11.0, pad=4)
ax_b.text(0.025, 0.94, "(b)", transform=ax_b.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

# Panel (c): Episode 2 (Dec 16-23, 2025)
sub2 = df[(df["date"] >= w2_s) & (df["date"] <= w2_e)].copy()
ax_c.plot(sub2["date"], sub2["obs_mean"], color=C_OBS, lw=2.0, zorder=3)
ax_c.plot(sub2["date"], sub2["hourly_agg_mean"], color=C_HOURLY, lw=2.1, zorder=4)
ax_c.plot(sub2["date"], sub2["direct_daily_mean"], color=C_DIRECT, lw=2.0, ls="--", zorder=5)
ax_c.fill_between(
    sub2["date"], sub2["direct_daily_mean"], sub2["hourly_agg_mean"],
    where=(sub2["hourly_agg_mean"] >= sub2["direct_daily_mean"]),
    color="#0072B2", alpha=0.10, interpolate=True, zorder=2
)
ax_c.axhline(75.0, color="#666666", lw=0.90, ls=":", zorder=2)

ax_c.set_xlim(pd.Timestamp("2025-12-15 18:00"), pd.Timestamp("2025-12-23 06:00"))
ax_c.set_ylim(10, 108)
ax_c.set_yticks([25, 50, 75, 100])
ax_c.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[16, 18, 20, 22]))
ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax_c.set_xlabel("Episode 2: Dec 16–23, 2025", fontsize=12.0, labelpad=5)
ax_c.tick_params(axis="both", labelsize=11.0, pad=4)
ax_c.text(0.025, 0.94, "(c)", transform=ax_c.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

for ax in (ax_a, ax_b, ax_c):
    for spine in ax.spines.values():
        spine.set_color("#000000")
        spine.set_linewidth(1.0)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
plt.close(fig)
print(f"Saved 600 DPI Fig. 4 (Option A) to: {OUT_PATH}")
