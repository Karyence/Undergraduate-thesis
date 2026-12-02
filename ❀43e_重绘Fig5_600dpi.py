# -*- coding: utf-8 -*-
"""
43e. 按 Environmental Pollution 期刊规范绘制正文 Fig. 5（2x2 分层误差、超标检出与 2.3457 亿人群暴露负担，600 DPI）
数据严格对齐 40 号分层验证与 42_v2 全人群校准口径（234.57M）。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

HIA_JSON = "/home/wangzonghan/1/EP_HIA_Results/EP_Mortality_HIA_Summary.json"
OUT_PATH = "/home/wangzonghan/1/EP_Figures/Fig5.png"

# 从 42_v2 实测 JSON 读取校准后的 234.57M 暴露指标（避免手填误差）
with open(HIA_JSON, "r", encoding="utf-8") as f:
    hia = json.load(f)

exp_chk = hia.get("exposure_calibration_check", {})
pwe_ann_h = float(exp_chk.get("annual_pwe_hourly_ugm3", 33.72))
pwe_ann_d = float(exp_chk.get("annual_pwe_direct_ugm3", 31.81))
pwe_win_h = float(exp_chk.get("winter_pwe_hourly_ugm3", 52.89))
pwe_win_d = float(exp_chk.get("winter_pwe_direct_ugm3", 49.94))
exc_day_h = float(exp_chk.get("exceed_days_per_person_hourly", 15.69))
exc_day_d = float(exp_chk.get("exceed_days_per_person_direct", 11.78))

C_HOURLY = "#0072B2"
C_DIRECT = "#D62728"

fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), dpi=600)
fig.patch.set_facecolor("white")
plt.subplots_adjust(wspace=0.28, hspace=0.32)

ax_a, ax_b = axes[0, 0], axes[0, 1]
ax_c, ax_d = axes[1, 0], axes[1, 1]
w = 0.34

# ── Panel (a): Concentration-stratified RMSE ──
cats_a = ["Low\n(<35)", "Moderate\n(35–75)", "High\n(≥75)"]
rmse_h = [6.55, 8.98, 21.72]
rmse_d = [6.77, 9.63, 24.34]
x_a = np.arange(len(cats_a))

b1 = ax_a.bar(x_a - w/2, rmse_h, width=w, color=C_HOURLY, edgecolor="#222222", lw=0.65, label="Hourly-to-daily", zorder=3)
b2 = ax_a.bar(x_a + w/2, rmse_d, width=w, color=C_DIRECT, edgecolor="#222222", lw=0.65, label="Direct daily", zorder=3)

for i in range(len(cats_a)):
    ax_a.text(x_a[i] - w/2, rmse_h[i] + 0.45, f"{rmse_h[i]:.2f}", ha="center", va="bottom", fontsize=9.8, color="#111111")
    ax_a.text(x_a[i] + w/2, rmse_d[i] + 0.45, f"{rmse_d[i]:.2f}", ha="center", va="bottom", fontsize=9.8, color="#111111")
    pct = (rmse_h[i] - rmse_d[i]) / rmse_d[i] * 100.0
    ax_a.text(x_a[i], max(rmse_h[i], rmse_d[i]) + 2.15, f"{pct:.1f}%", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=C_HOURLY)

ax_a.set_xticks(x_a)
ax_a.set_xticklabels(cats_a, fontsize=11.0)
ax_a.set_ylim(0, 30.0)
ax_a.set_yticks([0, 5, 10, 15, 20, 25, 30])
ax_a.set_ylabel(r"RMSE ($\mathrm{\mu g/m^3}$)", fontsize=12.0, labelpad=5)
ax_a.tick_params(axis="y", labelsize=10.8)
ax_a.text(0.03, 0.94, "(a)", transform=ax_a.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

# ── Panel (b): Concentration-stratified Mean Error (ME) ──
me_h = [3.03, -1.26, -15.81]
me_d = [2.88, -2.76, -18.06]
x_b = np.arange(len(cats_a))

ax_b.bar(x_b - w/2, me_h, width=w, color=C_HOURLY, edgecolor="#222222", lw=0.65, zorder=3)
ax_b.bar(x_b + w/2, me_d, width=w, color=C_DIRECT, edgecolor="#222222", lw=0.65, zorder=3)
ax_b.axhline(0.0, color="#000000", lw=0.95, zorder=4)

for i in range(len(cats_a)):
    if me_h[i] >= 0:
        ax_b.text(x_b[i] - w/2, me_h[i] + 0.45, f"+{me_h[i]:.2f}", ha="center", va="bottom", fontsize=9.6, color="#111111")
    else:
        ax_b.text(x_b[i] - w/2, me_h[i] - 0.55, f"{me_h[i]:.2f}", ha="center", va="top", fontsize=9.6, color="#111111")
    if me_d[i] >= 0:
        ax_b.text(x_b[i] + w/2, me_d[i] + 0.45, f"+{me_d[i]:.2f}", ha="center", va="bottom", fontsize=9.6, color="#111111")
    else:
        ax_b.text(x_b[i] + w/2, me_d[i] - 0.55, f"{me_d[i]:.2f}", ha="center", va="top", fontsize=9.6, color="#111111")

ax_b.set_xticks(x_b)
ax_b.set_xticklabels(cats_a, fontsize=11.0)
ax_b.set_ylim(-22.5, 10.5)
ax_b.set_yticks([-20, -15, -10, -5, 0, 5, 10])
ax_b.set_ylabel(r"Mean error ($\mathrm{\mu g/m^3}$)", fontsize=12.0, labelpad=5)
ax_b.tick_params(axis="y", labelsize=10.8)
ax_b.text(0.03, 0.94, "(b)", transform=ax_b.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

# ── Panel (c): Exceedance-day detection (PM2.5 >= 75 ug/m3) ──
cats_c = ["POD", "CSI", "F1-score", "FAR"]
val_ch = [62.2, 55.5, 71.4, 16.3]
val_cd = [57.9, 52.7, 69.1, 14.5]
x_c = np.arange(len(cats_c))

ax_c.bar(x_c - w/2, val_ch, width=w, color=C_HOURLY, edgecolor="#222222", lw=0.65, zorder=3)
ax_c.bar(x_c + w/2, val_cd, width=w, color=C_DIRECT, edgecolor="#222222", lw=0.65, zorder=3)

for i in range(len(cats_c)):
    ax_c.text(x_c[i] - w/2, val_ch[i] + 1.2, f"{val_ch[i]:.1f}", ha="center", va="bottom", fontsize=9.5, color="#111111")
    ax_c.text(x_c[i] + w/2, val_cd[i] + 1.2, f"{val_cd[i]:.1f}", ha="center", va="bottom", fontsize=9.5, color="#111111")
    diff = val_ch[i] - val_cd[i]
    ax_c.text(x_c[i], max(val_ch[i], val_cd[i]) + 6.0, f"+{diff:.1f} pp", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_HOURLY if i < 3 else "#555555")

ax_c.set_xticks(x_c)
ax_c.set_xticklabels(cats_c, fontsize=11.0)
ax_c.set_ylim(0, 88)
ax_c.set_yticks([0, 20, 40, 60, 80])
ax_c.set_ylabel("Classification metric (%)", fontsize=12.0, labelpad=5)
ax_c.tick_params(axis="y", labelsize=10.8)
ax_c.text(0.03, 0.94, "(c)", transform=ax_c.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

# ── Panel (d): Population exposure burden (234.57M residents, 2025 calibrated) ──
ax_d.tick_params(axis="y", right=False)
ax_d2 = ax_d.twinx()
ax_d2.tick_params(axis="y", direction="in", labelsize=10.8, length=4.0, width=0.9)

x_d = np.array([0.0, 1.0, 2.25])
# Left axis: Annual & Winter PWE
ax_d.bar(x_d[0] - w/2, pwe_ann_h, width=w, color=C_HOURLY, edgecolor="#222222", lw=0.65, zorder=3)
ax_d.bar(x_d[0] + w/2, pwe_ann_d, width=w, color=C_DIRECT, edgecolor="#222222", lw=0.65, zorder=3)
ax_d.bar(x_d[1] - w/2, pwe_win_h, width=w, color=C_HOURLY, edgecolor="#222222", lw=0.65, zorder=3)
ax_d.bar(x_d[1] + w/2, pwe_win_d, width=w, color=C_DIRECT, edgecolor="#222222", lw=0.65, zorder=3)

# Right axis: Exceedance days per person
ax_d2.bar(x_d[2] - w/2, exc_day_h, width=w, color=C_HOURLY, edgecolor="#222222", lw=0.65, zorder=3)
ax_d2.bar(x_d[2] + w/2, exc_day_d, width=w, color=C_DIRECT, edgecolor="#222222", lw=0.65, zorder=3)

# Subtle dashed separator between PWE and Exceedance days
ax_d.axvline(1.62, color="#777777", lw=0.9, ls="--", zorder=2)

# Value & relative-diff labels
for idx, (vh, vd) in enumerate([(pwe_ann_h, pwe_ann_d), (pwe_win_h, pwe_win_d)]):
    ax_d.text(x_d[idx] - w/2, vh + 1.0, f"{vh:.2f}", ha="center", va="bottom", fontsize=9.4, color="#111111")
    ax_d.text(x_d[idx] + w/2, vd + 1.0, f"{vd:.2f}", ha="center", va="bottom", fontsize=9.4, color="#111111")
    pct = (vh - vd) / vd * 100.0
    ax_d.text(x_d[idx], max(vh, vd) + 4.8, f"+{pct:.1f}%", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=C_HOURLY)

ax_d2.text(x_d[2] - w/2, exc_day_h + 0.35, f"{exc_day_h:.2f}", ha="center", va="bottom", fontsize=9.4, color="#111111")
ax_d2.text(x_d[2] + w/2, exc_day_d + 0.35, f"{exc_day_d:.2f}", ha="center", va="bottom", fontsize=9.4, color="#111111")
pct_exc = (exc_day_h - exc_day_d) / exc_day_d * 100.0
ax_d2.text(x_d[2], max(exc_day_h, exc_day_d) + 1.55, f"+{pct_exc:.1f}%", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=C_HOURLY)

ax_d.set_xticks(x_d)
ax_d.set_xticklabels(["Annual\nPWE", "Winter\nPWE", "Exceedance\ndays"], fontsize=11.0)
ax_d.set_xlim(-0.55, 2.85)
ax_d.set_ylim(0, 68)
ax_d.set_yticks([0, 15, 30, 45, 60])
ax_d.set_ylabel(r"PWE ($\mathrm{\mu g/m^3}$)", fontsize=12.0, labelpad=5)
ax_d.tick_params(axis="y", labelsize=10.8)

ax_d2.set_ylim(0, 21.0)
ax_d2.set_yticks([0, 5, 10, 15, 20])
ax_d2.set_ylabel("Exceedance days (d/person/yr)", fontsize=11.5, labelpad=6)

ax_d.text(0.03, 0.94, "(d)", transform=ax_d.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

# Top centered 1-row legend for whole figure
fig.legend(
    handles=[b1, b2],
    labels=["Hourly-to-daily", "Direct daily"],
    loc="upper center",
    bbox_to_anchor=(0.50, 0.965),
    ncol=2,
    frameon=False,
    fontsize=12.5,
    handlelength=1.8,
    handletextpad=0.5,
    columnspacing=2.6,
)

for ax in (ax_a, ax_b, ax_c, ax_d, ax_d2):
    for spine in ax.spines.values():
        spine.set_color("#000000")
        spine.set_linewidth(1.0)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
plt.close(fig)
print(f"Saved 600 DPI Fig. 5 to: {OUT_PATH}")
