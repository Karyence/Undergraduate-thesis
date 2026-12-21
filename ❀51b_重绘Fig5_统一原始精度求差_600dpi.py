#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀51_重绘Fig5_站点分层验证与区域暴露_600dpi.py
1. 将已封板定稿的 Fig2_v2.png / Fig2_v2.pdf 归入 EP_BaseFix_Outputs/EP_Sealed_Final_Figures_600dpi/Fig2.png (.pdf)。
2. 直接读取 EP_44Stations_Daily_Scatter_14808.csv 与 EP_BaseFix_Verification_Report.json 实算绘制 Fig. 5：
   - (a)(b)(c) 44 个独立检验站点分浓度区间 RMSE、Mean error 与 ≥75 μg/m³ 超标事件分类指标（POD, CSI, F1-score, FAR）；
   - (d)(e) 全区 100% 面积守恒人口（333.45M）+ UTC+8 + 9 省完整土地覆盖下的年均/冬季 PWE 与人均超标天数对比。
3. 自动备份服务器已有旧版 Fig5（不覆盖原文件），输出 600 DPI 高清 PNG 与白底矢量 PDF（Fig5_v2.png / Fig5_v2.pdf）。
"""
import json, os, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Patch
from PIL import Image

SERIF_STACK = [
    "Times New Roman", "Liberation Serif", "STIXGeneral", "Nimbus Roman", "Times", "DejaVu Serif"
]
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": SERIF_STACK,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "axes.linewidth": 1.05,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.major.width": 0.95,
    "ytick.major.width": 0.95,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
})

REPO_DIR = "/home/wangzonghan/1" if os.path.exists("/home/wangzonghan/1/EP_BaseFix_Outputs") else os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(REPO_DIR, "EP_BaseFix_Outputs", "EP_Figures_600dpi")
SEALED_DIR = os.path.join(REPO_DIR, "EP_BaseFix_Outputs", "EP_Sealed_Final_Figures_600dpi")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(SEALED_DIR, exist_ok=True)


def find_file(rel_candidates):
    for rel in rel_candidates:
        p = rel if os.path.isabs(rel) else os.path.join(REPO_DIR, rel)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing required input among: {rel_candidates}")


def fmt_signed(v, decimals=2, suffix=""):
    sign = "+" if v >= 0 else "\u2212"
    return f"{sign}{abs(v):.{decimals}f}{suffix}"


def style_clean_ax(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(1.05)
    ax.spines["bottom"].set_linewidth(1.05)
    ax.tick_params(axis="both", top=False, right=False, labelsize=11.4, colors="#111111", width=0.95, length=4.0)


def main():
    # 归档已封板的 Fig2
    for ext in ():
        src_f2 = os.path.join(FIG_DIR, f"Fig2_v2.{ext}")
        if os.path.exists(src_f2):
            dst_f2 = os.path.join(SEALED_DIR, f"Fig2.{ext}")
            shutil.copy2(src_f2, dst_f2)
            print(f"[Sealed] 已归档封板 Fig2.{ext} -> {dst_f2}")

    # 备份已有旧版 Fig5（不覆盖原文件）
    bak_p = os.path.join(FIG_DIR, "Fig5_v1_backup.png")
    if not os.path.exists(bak_p):
        for cand in [
            os.path.join(FIG_DIR, "Fig5.png"),
            os.path.join(REPO_DIR, "EP_Figures", "Fig5.png"),
            os.path.join(REPO_DIR, "EP_Round4_Outputs", "Fig5.png"),
        ]:
            if os.path.exists(cand):
                shutil.copy2(cand, bak_p)
                print(f"[Backup] 已保留旧版备份: {cand} -> {bak_p}")
                break

    st_csv = find_file([
        "EP_Fig1_Fig4_Stats/EP_44Stations_Daily_Scatter_14808.csv",
        "ep_final_figs/EP_44Stations_Daily_Scatter_14808.csv",
    ])
    rep_json = find_file([
        "EP_BaseFix_Outputs/EP_BaseFix_Verification_Report.json",
        "basefix_pulled/EP_BaseFix_Verification_Report.json",
    ])

    df = pd.read_csv(st_csv)
    assert len(df) == 14808, f"Expected 14808 station-days, got {len(df)}"
    rep = json.load(open(rep_json, "r", encoding="utf-8"))
    ap = rep["3_Station_vs_Grid_After_UTC8_Fix"]["All_Populated_Cells"]

    rmse_h, rmse_d = [], []
    me_h, me_d = [], []
    for lo, hi in [(-1.0, 35.0), (35.0, 75.0), (75.0, 9999.0)]:
        sub = df[(df["obs_daily"] >= lo) & (df["obs_daily"] < hi)]
        oh = sub["obs_daily"].values
        ph = sub["pred_hourly_agg"].values
        pd_ = sub["pred_direct_daily"].values
        rmse_h.append(float(np.sqrt(np.mean((ph - oh) ** 2))))
        rmse_d.append(float(np.sqrt(np.mean((pd_ - oh) ** 2))))
        me_h.append(float(np.mean(ph - oh)))
        me_d.append(float(np.mean(pd_ - oh)))

    o75 = df["obs_daily"].values >= 75.0
    def calc_cls(pred_arr):
        p75 = pred_arr >= 75.0
        tp = float(np.sum(o75 & p75))
        fn = float(np.sum(o75 & (~p75)))
        fp = float(np.sum((~o75) & p75))
        pod = tp / (tp + fn) * 100.0
        csi = tp / (tp + fn + fp) * 100.0
        f1 = 2.0 * tp / (2.0 * tp + fp + fn) * 100.0
        far = fp / (tp + fp) * 100.0
        return [pod, csi, f1, far]

    rmse_diff = [h_v - d_v for h_v, d_v in zip(rmse_h, rmse_d)]
    me_diff = [h_v - d_v for h_v, d_v in zip(me_h, me_d)]

    val_ch = calc_cls(df["pred_hourly_agg"].values)
    val_cd = calc_cls(df["pred_direct_daily"].values)
    diff_c = [h_v - d_v for h_v, d_v in zip(val_ch, val_cd)]

    pwe_ann = ap["PWE_annual_H_D_diff_pct"]
    pwe_win = ap["PWE_winter_H_D_diff_pct"]
    exc_pop = ap["pop_exc75_days_H_D_diff_pct"]

    C_HOURLY, E_HOURLY = "#B9DCF2", "#4A86B8"
    C_DIRECT, E_DIRECT = "#F4C2CE", "#C76D82"
    DIFF_COL = "#1F4E79"

    fig = plt.figure(figsize=(11.0, 7.35), dpi=600)
    fig.patch.set_facecolor("white")

    outer = gridspec.GridSpec(2, 1, height_ratios=[1.08, 1.0], hspace=0.49,
                              left=0.088, right=0.960, top=0.952, bottom=0.145)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.0, 1.0, 1.24], wspace=0.37)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_top[0, 2])

    w = 0.36
    cats_a = ["Low\n(<35)", "Moderate\n(35\u201375)", "High\n(\u226575)"]

    # (a) RMSE
    style_clean_ax(ax_a)
    x_a = np.arange(len(cats_a))
    b1 = ax_a.bar(x_a - w / 2, rmse_h, width=w, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    b2 = ax_a.bar(x_a + w / 2, rmse_d, width=w, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
    for i in range(len(cats_a)):
        dh_r, dd_r = round(rmse_h[i], 2), round(rmse_d[i], 2)
        ax_a.text(x_a[i] - w / 2 - 0.04, rmse_h[i] + 0.45, f"{dh_r:.2f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#111111")
        ax_a.text(x_a[i] + w / 2 + 0.04, rmse_d[i] + 0.45, f"{dd_r:.2f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#111111")
        ax_a.text(x_a[i], max(rmse_h[i], rmse_d[i]) + 2.55, fmt_signed(rmse_diff[i], 2), ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=DIFF_COL)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(cats_a, fontsize=11.0)
    ax_a.set_ylim(0, 30.5)
    ax_a.set_yticks([0, 7, 14, 21, 28])
    ax_a.set_ylabel("RMSE (\u03bcg/m\u00b3)", fontsize=12.5, labelpad=5)
    ax_a.text(0.50, -0.26, "(a)", transform=ax_a.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

    # (b) Mean error
    style_clean_ax(ax_b)
    x_b = np.arange(len(cats_a))
    ax_b.bar(x_b - w / 2, me_h, width=w, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    ax_b.bar(x_b + w / 2, me_d, width=w, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
    ax_b.axhline(0.0, color="#666666", lw=0.90, ls="--", zorder=2)
    for i in range(len(cats_a)):
        mh_r, md_r = round(me_h[i], 2), round(me_d[i], 2)
        if me_h[i] >= 0:
            ax_b.text(x_b[i] - w / 2 - 0.06, me_h[i] + 0.45, fmt_signed(mh_r, 2), ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
            ax_b.text(x_b[i] + w / 2 + 0.06, me_d[i] + 0.45, fmt_signed(md_r, 2), ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
            ax_b.text(x_b[i], max(me_h[i], me_d[i]) + 2.45, fmt_signed(me_diff[i], 2), ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=DIFF_COL)
        else:
            off_l = 0.09 if i == 2 else 0.06
            off_r = 0.07 if i == 2 else 0.06
            ax_b.text(x_b[i] - w / 2 - off_l, me_h[i] - 0.65, fmt_signed(mh_r, 2), ha="center", va="top", fontsize=9.3, fontweight="bold", color="#111111")
            ax_b.text(x_b[i] + w / 2 + off_r, me_d[i] - 0.65, fmt_signed(md_r, 2), ha="center", va="top", fontsize=9.3, fontweight="bold", color="#111111")
            ax_b.text(x_b[i], 0.85, fmt_signed(me_diff[i], 2), ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=DIFF_COL)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(cats_a, fontsize=11.0)
    ax_b.set_ylim(-23.2, 8.8)
    ax_b.set_yticks([-20, -10, 0, 5])
    ax_b.set_ylabel("Mean error (\u03bcg/m\u00b3)", fontsize=12.5, labelpad=4)
    ax_b.text(0.50, -0.26, "(b)", transform=ax_b.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

    # (c) Exceedance metrics
    style_clean_ax(ax_c)
    cats_c = ["POD", "CSI", "F1-score", "FAR"]
    x_c = np.arange(len(cats_c))
    wc = 0.36
    ax_c.bar(x_c - wc / 2, val_ch, width=wc, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    ax_c.bar(x_c + wc / 2, val_cd, width=wc, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
    for i in range(len(cats_c)):
        ax_c.text(x_c[i] - wc / 2 - 0.04, val_ch[i] + 1.2, f"{val_ch[i]:.1f}", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
        ax_c.text(x_c[i] + wc / 2 + 0.04, val_cd[i] + 1.2, f"{val_cd[i]:.1f}", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
        ax_c.text(x_c[i], max(val_ch[i], val_cd[i]) + 7.2, fmt_signed(diff_c[i], 1, " pp"), ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=DIFF_COL)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(cats_c, fontsize=11.0)
    ax_c.set_ylim(0, 89)
    ax_c.set_yticks([0, 20, 40, 60, 80])
    ax_c.set_ylabel("Exceedance metrics (%)", fontsize=12.5, labelpad=5)
    ax_c.text(0.50, -0.26, "(c)", transform=ax_c.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.45, 1.0], wspace=0.34)
    ax_d = fig.add_subplot(gs_bot[0, 0])
    ax_e = fig.add_subplot(gs_bot[0, 1])

    # (d) Annual & Winter PWE
    style_clean_ax(ax_d)
    cats_d = ["Annual PWE", "Winter PWE"]
    val_dh = [pwe_ann[0], pwe_win[0]]
    val_dd = [pwe_ann[1], pwe_win[1]]
    diff_d_txt = [
        f"{fmt_signed(pwe_ann[2], 2)} ({fmt_signed(pwe_ann[3], 1, '%')})",
        f"{fmt_signed(pwe_win[2], 2)} ({fmt_signed(pwe_win[3], 1, '%')})",
    ]
    x_d = np.arange(len(cats_d))
    w_d = 0.29
    ax_d.bar(x_d - w_d / 2, val_dh, width=w_d, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    ax_d.bar(x_d + w_d / 2, val_dd, width=w_d, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
    for i in range(len(cats_d)):
        ax_d.text(x_d[i] - w_d / 2, val_dh[i] + 1.0, f"{val_dh[i]:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color="#111111")
        ax_d.text(x_d[i] + w_d / 2, val_dd[i] + 1.0, f"{val_dd[i]:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color="#111111")
        ax_d.text(x_d[i], max(val_dh[i], val_dd[i]) + 5.3, diff_d_txt[i], ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=DIFF_COL)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(cats_d, fontsize=11.8)
    ax_d.set_xlim(-0.55, 1.55)
    ax_d.set_ylim(0, 65.5)
    ax_d.set_yticks([0, 20, 40, 60])
    ax_d.set_ylabel("PWE (\u03bcg/m\u00b3)", fontsize=12.5, labelpad=5)
    ax_d.text(0.50, -0.17, "(d)", transform=ax_d.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

    # (e) Annual exceedance days per person
    style_clean_ax(ax_e)
    w_e = 0.29
    exc_h, exc_d = exc_pop[0], exc_pop[1]
    exc_diff_txt = f"{fmt_signed(exc_pop[2], 2)} ({fmt_signed(exc_pop[3], 1, '%')})"
    ax_e.bar([-w_e / 2], [exc_h], width=w_e, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
    ax_e.bar([w_e / 2], [exc_d], width=w_e, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
    ax_e.text(-w_e / 2, exc_h + 0.40, f"{exc_h:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color="#111111")
    ax_e.text(w_e / 2, exc_d + 0.40, f"{exc_d:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color="#111111")
    ax_e.text(0.0, exc_h + 2.05, exc_diff_txt, ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=DIFF_COL)
    ax_e.set_xticks([0.0])
    ax_e.set_xticklabels([r"Single-day $\mathrm{PM_{2.5}}$" + " \u2265 75 \u03bcg/m\u00b3"], fontsize=11.4)
    ax_e.set_xlim(-0.55, 0.55)
    ax_e.set_ylim(0, 22.8)
    ax_e.set_yticks([0, 5, 10, 15, 20])
    ax_e.set_ylabel("Annual exceedance (days/person)", fontsize=12.5, labelpad=5)
    ax_e.text(0.50, -0.17, "(e)", transform=ax_e.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

    box_top = FancyBboxPatch((0.015, 0.504), 0.970, 0.474, boxstyle="round,pad=0.008,rounding_size=0.022",
                             transform=fig.transFigure, facecolor="none", edgecolor="#FFFFFF", linewidth=1.05, linestyle="-", zorder=0)
    box_bot = FancyBboxPatch((0.015, 0.072), 0.970, 0.408, boxstyle="round,pad=0.008,rounding_size=0.022",
                             transform=fig.transFigure, facecolor="none", edgecolor="#FFFFFF", linewidth=1.05, linestyle="-", zorder=0)
    fig.patches.extend([box_top, box_bot])

    h_diff = Patch(facecolor="none", edgecolor="none")
    leg = fig.legend(
        handles=[b1, b2, h_diff],
        labels=["Hourly-to-daily (H)", "Direct daily (D)", "Pathway difference (H \u2212 D)"],
        loc="lower center", bbox_to_anchor=(0.50, 0.004), ncol=3, frameon=False,
        fontsize=12.4, handlelength=2.1, handletextpad=0.55, columnspacing=2.4,
    )
    leg.get_texts()[2].set_color(DIFF_COL)
    leg.get_texts()[2].set_fontweight("bold")

    out_png = os.path.join(FIG_DIR, "Fig5_v2_51b_rawdiff_verify.png")
    out_pdf = os.path.join(FIG_DIR, "Fig5_v2_51b_rawdiff_verify.pdf")
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)

    im = Image.open(out_png)
    print(f"✅ 51_FIG5_V2_DONE | PNG={im.size[0]}x{im.size[1]} px @ {round(im.info.get('dpi',(0,0))[0])} DPI | PDF={os.path.getsize(out_pdf)/1024:.1f} KB")
    print(f"   PWE Annual: H={pwe_ann[0]:.2f}, D={pwe_ann[1]:.2f}, diff={pwe_ann[2]:+.2f} ({pwe_ann[3]:+.2f}%)")
    print(f"   PWE Winter: H={pwe_win[0]:.2f}, D={pwe_win[1]:.2f}, diff={pwe_win[2]:+.2f} ({pwe_win[3]:+.2f}%)")
    print(f"   Exc >=75d : H={exc_pop[0]:.2f}, D={exc_pop[1]:.2f}, diff={exc_pop[2]:+.2f} ({exc_pop[3]:+.2f}%)")


if __name__ == "__main__":
    main()
