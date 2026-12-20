#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀50_重绘Fig2_EP方法框架图_v2.py
按 Environmental Pollution 方法框架图规范优化 Fig. 2：
1. 自动备份服务器上已有的旧版 Fig2（不覆盖任何旧图与旧脚本），另存 Fig2_v2.png (600 DPI) 与白底矢量 Fig2_v2.pdf。
2. 删除双路径随机森林框内超参数（K, depth, min_leaf），垂直居中决策树并增加留白。
3. 统一双路径标题：Hourly-to-Daily (H): Predict-then-Aggregate 与 Direct Daily (D): Smooth-then-Predict。
4. 更新输入层文字并按渲染实测像素自动分配四框完全等距的水平留白。
5. 24-h Mean 统一改为 Daily Mean，消除相邻重复 Daily 字样。
6. 子图 (c) 改为从 1-km Daily & Annual PM2.5 并列分叉引出 Population-Weighted Exposure 与 Long- and Short-Term Attributable Mortality。
7. 减淡外围浅灰色边框，统一线宽、箭头尺寸与直角端点闭合，内置文本框像素级越界校验。
"""
import os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from PIL import Image

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman", "Liberation Serif", "STIXGeneral", "Nimbus Roman", "Times", "DejaVu Serif"
]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False

REPO_DIR = "/home/wangzonghan/1" if os.path.exists("/home/wangzonghan/1") else os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(REPO_DIR, "EP_BaseFix_Outputs", "EP_Figures_600dpi")
os.makedirs(OUT_DIR, exist_ok=True)

# 备份已有旧版 Fig2（不覆盖原文件）
bak_path = os.path.join(OUT_DIR, "Fig2_v1_backup.png")
if not os.path.exists(bak_path):
    for cand in [
        os.path.join(OUT_DIR, "Fig2.png"),
        os.path.join(REPO_DIR, "EP_Figures", "Fig2.png"),
        os.path.join(REPO_DIR, "EP_Round4_Outputs", "Fig2.png"),
    ]:
        if os.path.exists(cand):
            shutil.copy2(cand, bak_path)
            print(f"[Backup] 已保留旧版备份: {cand} -> {bak_path}")
            break

FS_STAGE = 13.8
FS_MAIN = 12.0
FS_TILE = 10.9
FS_SUB = 10.8
FS_TREE = 10.1

INK = "#1E242B"
LINE_DARK = "#374151"
STAGE_BG = "#FAFBFD"
STAGE_EDGE = "#D4DCE3"
HDR_BAR = "#EDF1F5"

P1_LINE, P1_FILL, P1_HDR = "#1F4E79", "#F2F6FB", "#D7E5F3"
P2_LINE, P2_FILL, P2_HDR = "#6E655D", "#F7F6F4", "#EAE6E1"
CRIMSON = "#A63636"

LW_STAGE = 0.80
LW_BOX = 0.95
LW_ARROW = 1.10
ARROW_STYLE = "-|>,head_length=0.40,head_width=0.21"


def optical_y(y_mid, fs, multiline=False, has_math_tall=False):
    if has_math_tall:
        return y_mid - 0.0004
    if multiline:
        return y_mid - 0.0010
    return y_mid - 0.0020 * (fs / 12.0)


def measure_equal_pad_widths(ax, fig, titles, fs, total_box_w=0.904):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_w_px = ax.get_window_extent(renderer).width
    txt_ws = []
    for t in titles:
        tmp = ax.text(0.5, 0.5, t, fontsize=fs, fontweight="bold")
        fig.canvas.draw()
        txt_ws.append(tmp.get_window_extent(renderer).width / ax_w_px)
        tmp.remove()
    extra_per_box = (total_box_w - sum(txt_ws)) / len(titles)
    return [round(tw + extra_per_box, 6) for tw in txt_ws]


def main():
    fig, ax = plt.subplots(figsize=(10.0, 7.80), dpi=600)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    audited_boxes = []

    def draw_tile(x, y, w, h, title, fc="#FFFFFF", ec=LINE_DARK, lw=LW_BOX, tc=INK,
                  fs=FS_TILE, bold=True, ls="-", tag_id=None, min_pad_px=12):
        rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3)
        ax.add_patch(rect)
        is_multi = "\n" in title
        has_tall = (r"\frac" in title) or (r"\hat" in title) or (r"\bar" in title)
        yc = optical_y(y + h / 2, fs, multiline=is_multi, has_math_tall=has_tall)
        txt = ax.text(
            x + w / 2, yc, title, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal",
            color=tc, zorder=5, linespacing=1.24
        )
        audited_boxes.append((tag_id or title.replace("\n", " "), rect, txt, min_pad_px))
        return rect, txt

    def ortho_arrow(x1, y1, x2, y2, color=LINE_DARK, lw=LW_ARROW):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle=ARROW_STYLE, color=color, lw=lw, shrinkA=0, shrinkB=0),
            zorder=6
        )

    def draw_decision_tree(cx, cy, scale_x, scale_y, color, fill_light, label):
        r_y = cy + scale_y * 0.44
        m_y = cy + scale_y * 0.05
        l1_x, r1_x = cx - scale_x * 0.31, cx + scale_x * 0.31
        b_y = cy - scale_y * 0.34
        leaves_x = [cx - scale_x * 0.46, cx - scale_x * 0.155, cx + scale_x * 0.155, cx + scale_x * 0.46]

        mid1 = (r_y + m_y) / 2
        ax.plot([cx, cx], [r_y, mid1], color=color, lw=0.90, solid_capstyle="projecting", zorder=5)
        ax.plot([l1_x, r1_x], [mid1, mid1], color=color, lw=0.90, solid_capstyle="projecting", zorder=5)
        ax.plot([l1_x, l1_x], [mid1, m_y], color=color, lw=0.90, solid_capstyle="projecting", zorder=5)
        ax.plot([r1_x, r1_x], [mid1, m_y], color=color, lw=0.90, solid_capstyle="projecting", zorder=5)

        mid2 = (m_y + b_y) / 2
        for parent_x, (c1, c2) in [(l1_x, (leaves_x[0], leaves_x[1])), (r1_x, (leaves_x[2], leaves_x[3]))]:
            ax.plot([parent_x, parent_x], [m_y, mid2], color=color, lw=0.85, solid_capstyle="projecting", zorder=5)
            ax.plot([c1, c2], [mid2, mid2], color=color, lw=0.85, solid_capstyle="projecting", zorder=5)
            ax.plot([c1, c1], [mid2, b_y], color=color, lw=0.85, solid_capstyle="projecting", zorder=5)
            ax.plot([c2, c2], [mid2, b_y], color=color, lw=0.85, solid_capstyle="projecting", zorder=5)

        rad = 0.0062
        ax.add_patch(Circle((cx, r_y), rad, fc=color, ec="white", lw=0.6, zorder=7))
        for nx in [l1_x, r1_x]:
            ax.add_patch(Circle((nx, m_y), rad * 0.9, fc=fill_light, ec=color, lw=0.90, zorder=7))
        for lx in leaves_x:
            ax.add_patch(Rectangle((lx - 0.0048, b_y - 0.0048), 0.0096, 0.0096, fc="#FFFFFF", ec=color, lw=0.85, zorder=7))

        ax.text(cx, b_y - 0.013, label, ha="center", va="top", fontsize=FS_TREE, color=color, fontweight="bold", zorder=6)

    def draw_feature_matrix_clean(cx, cy, w, h, color, fill_light, label, hourly=True):
        icon_cy = cy + 0.012
        x, y = cx - w / 2, icon_cy - h / 2
        if hourly:
            for off in [0.010, 0.005, 0.0]:
                ax.add_patch(Rectangle(
                    (x + off, y + off), w - 0.010, h - 0.010,
                    fc=fill_light if off > 0 else "#FFFFFF", ec=color, lw=0.95, zorder=4 + int(off == 0)
                ))
            fx, fy, fw, fh = x, y, w - 0.010, h - 0.010
            for k in [1, 2, 3]:
                ax.plot([fx + fw * k / 4, fx + fw * k / 4], [fy, fy + fh], color=color, lw=0.45, alpha=0.42, zorder=6)
            for k in [1, 2]:
                ax.plot([fx, fx + fw], [fy + fh * k / 3, fy + fh * k / 3], color=color, lw=0.45, alpha=0.42, zorder=6)
            left_edge, right_edge = x, x + w
            lbl_y = fy - 0.008
        else:
            fx, fy, fw, fh = x + 0.003, y + 0.004, w - 0.006, h - 0.008
            ax.add_patch(Rectangle((fx, fy), fw, fh, fc="#FFFFFF", ec=color, lw=0.95, zorder=5))
            for k in [1, 2, 3]:
                ax.plot([fx + fw * k / 4, fx + fw * k / 4], [fy, fy + fh], color=color, lw=0.45, alpha=0.42, zorder=6)
            ax.plot([fx, fx + fw], [fy + fh / 2, fy + fh / 2], color=color, lw=0.45, alpha=0.42, zorder=6)
            left_edge, right_edge = fx, fx + fw
            lbl_y = fy - 0.0065

        ax.text(cx, lbl_y, label, ha="center", va="top", fontsize=FS_TREE, color=INK, fontweight="bold", zorder=6)
        return left_edge, right_edge

    def draw_mini_spatial_split(x, y, w, h):
        ax.add_patch(Rectangle((x, y), w, h, fc="#EEF2F5", ec=LINE_DARK, lw=0.80, zorder=5))
        rng = np.random.default_rng(11)
        tx = x + rng.uniform(0.008, w - 0.008, 13)
        ty = y + rng.uniform(0.008, h - 0.008, 13)
        ax.scatter(tx, ty, s=14, c="#FFFFFF", edgecolors=INK, linewidths=0.55, zorder=6)
        sx = [x + w * 0.24, x + w * 0.55, x + w * 0.78]
        sy = [y + h * 0.68, y + h * 0.34, y + h * 0.70]
        ax.scatter(sx, sy, s=38, marker="*", c=CRIMSON, edgecolors="#5C1212", linewidths=0.40, zorder=7)

    # (a) Multi-Source Inputs & Preprocessing
    a_y, a_h = 0.804, 0.182
    t1_h, t1_y = 0.052, 0.892
    ax.add_patch(Rectangle((0.015, a_y), 0.970, a_h, fc=STAGE_BG, ec=STAGE_EDGE, lw=LW_STAGE, zorder=1))
    ax.text(0.50, 0.967, "(a) Multi-Source Inputs & Preprocessing", ha="center", va="center",
            fontsize=FS_STAGE, fontweight="bold", color=INK, zorder=2)

    in_titles = [
        r"Observed $\mathbf{PM_{2.5}}$ (Target)",
        "VIIRS AOD & NDVI",
        "Meteorological Variables",
        "Terrain, Land Cover & Population",
    ]
    fs_in = 10.4
    in_widths = measure_equal_pad_widths(ax, fig, in_titles, fs=fs_in, total_box_w=0.904)
    in_gap = (0.970 - 0.030 - sum(in_widths)) / (len(in_widths) - 1)
    cur_x = 0.030
    in_xs = []
    for w in in_widths:
        in_xs.append(cur_x)
        cur_x += w + in_gap

    bus_y, prep_y, prep_h = 0.870, 0.814, 0.040
    centers = []
    for idx_b, (x, w, title) in enumerate(zip(in_xs, in_widths, in_titles)):
        draw_tile(x, t1_y, w, t1_h, title, fc="#FFFFFF", ec=LINE_DARK, lw=LW_BOX,
                  tc=INK, fs=fs_in, bold=True, tag_id=f"(a)_Input_{idx_b+1}", min_pad_px=15)
        cx = x + w / 2
        centers.append(cx)
        ax.plot([cx, cx], [t1_y, bus_y], color=LINE_DARK, lw=LW_BOX, solid_capstyle="projecting", zorder=5)

    ax.plot([centers[0], centers[-1]], [bus_y, bus_y], color=LINE_DARK, lw=LW_BOX, solid_capstyle="projecting", zorder=5)
    ortho_arrow(0.50, bus_y, 0.50, prep_y + prep_h, color=LINE_DARK, lw=LW_ARROW)

    prep_txt = "1-km Grid Alignment (UTC+8), AOD/NDVI Interpolation, Elevation Adjustment"
    draw_tile(0.030, prep_y, 0.940, prep_h, prep_txt, fc=HDR_BAR, ec=LINE_DARK, lw=0.90,
              tc=INK, fs=10.5, bold=False, tag_id="(a)_Prep_Strip", min_pad_px=30)

    ortho_arrow(0.50, a_y, 0.50, 0.778, color=LINE_DARK, lw=LW_ARROW)

    # (b) Dual-Pathway Random Forest Architecture
    b_stage_y, b_stage_h = 0.200, 0.578
    ax.add_patch(Rectangle((0.015, b_stage_y), 0.970, b_stage_h, fc="#FFFFFF", ec=STAGE_EDGE, lw=LW_STAGE, zorder=1))
    ax.text(0.50, 0.758, "(b) Dual-Pathway Random Forest Architecture", ha="center", va="center",
            fontsize=FS_STAGE, fontweight="bold", color=INK, zorder=2)

    hdr_h = 0.036
    rf_h = 0.132

    # Pathway H (Upper)
    b1_y, b1_h = 0.520, 0.212
    ax.add_patch(Rectangle((0.030, b1_y), 0.940, b1_h, fc=P1_FILL, ec=P1_LINE, lw=1.45, zorder=2))
    ax.add_patch(Rectangle((0.030, b1_y + b1_h - hdr_h), 0.940, hdr_h, fc=P1_HDR, ec=P1_LINE, lw=1.45, zorder=3))
    ax.text(
        0.50, optical_y(b1_y + b1_h - hdr_h / 2, FS_MAIN),
        "Hourly-to-Daily (H): Predict-then-Aggregate",
        ha="center", va="center", fontsize=FS_MAIN, fontweight="bold", color=P1_LINE, zorder=4
    )

    cy1 = b1_y + (b1_h - hdr_h) / 2
    _, right_m1 = draw_feature_matrix_clean(0.132, cy1, 0.082, 0.060, P1_LINE, P1_HDR, r"Hourly $\mathbf{X}_h$", hourly=True)
    ortho_arrow(right_m1 + 0.008, cy1, 0.238, cy1, color=P1_LINE, lw=LW_ARROW)

    rf1_x, rf1_w, rf1_y = 0.238, 0.300, cy1 - rf_h / 2
    ax.add_patch(Rectangle((rf1_x, rf1_y), rf1_w, rf_h, fc="#FFFFFF", ec=P1_LINE, lw=1.00, zorder=3))
    tree_cy1 = cy1 + 0.010
    draw_decision_tree(rf1_x + 0.070, tree_cy1, 0.088, 0.072, P1_LINE, P1_HDR, "Tree 1")
    ax.text(rf1_x + 0.150, tree_cy1 + 0.002, r"$\cdots$", ha="center", va="center", fontsize=16, fontweight="bold", color=P1_LINE, zorder=6)
    draw_decision_tree(rf1_x + 0.230, tree_cy1, 0.088, 0.072, P1_LINE, P1_HDR, "Tree K")

    ortho_arrow(rf1_x + rf1_w, cy1, 0.566, cy1, color=P1_LINE, lw=LW_ARROW)
    draw_tile(0.566, cy1 - 0.035, 0.102, 0.070, "Bagging\n" + r"$\frac{1}{K}\sum f_k$",
              fc="#FFFFFF", ec=P1_LINE, lw=1.00, tc=P1_LINE, fs=FS_SUB, tag_id="H_Bagging")
    ortho_arrow(0.668, cy1, 0.698, cy1, color=P1_LINE, lw=LW_ARROW)
    draw_tile(0.698, cy1 - 0.035, 0.094, 0.070, "Hourly\n" + r"$\hat{C}_h$",
              fc="#FFFFFF", ec=P1_LINE, lw=1.00, tc=INK, fs=FS_SUB, tag_id="H_Hourly_Ch")
    ortho_arrow(0.792, cy1, 0.822, cy1, color=P1_LINE, lw=LW_ARROW)
    draw_tile(0.822, cy1 - 0.035, 0.132, 0.070, "Daily Mean\n" + r"$\hat{C}_d$",
              fc=P1_HDR, ec=P1_LINE, lw=1.25, tc=P1_LINE, fs=FS_SUB, tag_id="H_DailyMean_Cd")

    # Pathway D (Lower)
    b2_y, b2_h = 0.288, 0.212
    ax.add_patch(Rectangle((0.030, b2_y), 0.940, b2_h, fc=P2_FILL, ec=P2_LINE, lw=1.10, linestyle="--", zorder=2))
    ax.add_patch(Rectangle((0.030, b2_y + b2_h - hdr_h), 0.940, hdr_h, fc=P2_HDR, ec=P2_LINE, lw=1.10, linestyle="--", zorder=3))
    ax.text(
        0.50, optical_y(b2_y + b2_h - hdr_h / 2, FS_MAIN),
        "Direct Daily (D): Smooth-then-Predict",
        ha="center", va="center", fontsize=FS_MAIN, fontweight="bold", color=P2_LINE, zorder=4
    )

    cy2 = b2_y + (b2_h - hdr_h) / 2
    draw_tile(0.042, cy2 - 0.029, 0.068, 0.058, "Daily\nMean",
              fc=P2_HDR, ec=P2_LINE, lw=1.00, tc=P2_LINE, fs=9.9, ls="-", tag_id="D_DailyMean", min_pad_px=10)
    left_m2, right_m2 = draw_feature_matrix_clean(0.175, cy2, 0.064, 0.058, P2_LINE, P2_HDR, r"$\bar{\mathbf{X}}_d$", hourly=False)
    ortho_arrow(0.110, cy2, left_m2 - 0.003, cy2, color=P2_LINE, lw=LW_ARROW)
    ortho_arrow(right_m2 + 0.005, cy2, 0.238, cy2, color=P2_LINE, lw=LW_ARROW)

    rf2_x, rf2_w, rf2_y = 0.238, 0.300, cy2 - rf_h / 2
    ax.add_patch(Rectangle((rf2_x, rf2_y), rf2_w, rf_h, fc="#FFFFFF", ec=P2_LINE, lw=0.95, linestyle="--", zorder=3))
    tree_cy2 = cy2 + 0.010
    draw_decision_tree(rf2_x + 0.070, tree_cy2, 0.088, 0.072, P2_LINE, P2_HDR, "Tree 1")
    ax.text(rf2_x + 0.150, tree_cy2 + 0.002, r"$\cdots$", ha="center", va="center", fontsize=16, fontweight="bold", color=P2_LINE, zorder=6)
    draw_decision_tree(rf2_x + 0.230, tree_cy2, 0.088, 0.072, P2_LINE, P2_HDR, "Tree K")

    ortho_arrow(rf2_x + rf2_w, cy2, 0.566, cy2, color=P2_LINE, lw=LW_ARROW)
    draw_tile(0.566, cy2 - 0.035, 0.102, 0.070, "Bagging\n" + r"$\frac{1}{K}\sum f_k$",
              fc="#FFFFFF", ec=P2_LINE, lw=0.95, tc=P2_LINE, fs=FS_SUB, ls="--", tag_id="D_Bagging")
    ortho_arrow(0.668, cy2, 0.822, cy2, color=P2_LINE, lw=LW_ARROW)
    draw_tile(0.822, cy2 - 0.035, 0.132, 0.070, "Direct\n" + r"$\hat{C}_d$",
              fc=P2_HDR, ec=P2_LINE, lw=1.00, tc=P2_LINE, fs=FS_SUB, ls="--", tag_id="D_Direct_Cd")

    # Spatial Validation Bar inside (b)
    vy, vh = 0.214, 0.056
    val_rect = Rectangle((0.030, vy), 0.940, vh, fc=STAGE_BG, ec=LINE_DARK, lw=LW_BOX, zorder=3)
    ax.add_patch(val_rect)
    draw_mini_spatial_split(0.044, vy + 0.006, 0.080, 0.044)
    val_txt = ax.text(
        0.545, optical_y(vy + vh / 2, 11.0),
        "K-Means Spatial Hold-Out: 254 Training & Validation, 44 Test Stations",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK, zorder=5
    )
    audited_boxes.append(("(b)_Spatial_Validation", val_rect, val_txt, 24))

    ortho_arrow(0.50, b_stage_y, 0.50, 0.174, color=LINE_DARK, lw=LW_ARROW)

    # (c) Outputs & Health Impact (Parallel Fork from 1-km PM2.5 Concentration Field)
    c_y, c_h = 0.014, 0.160
    ax.add_patch(Rectangle((0.015, c_y), 0.970, c_h, fc=STAGE_BG, ec=STAGE_EDGE, lw=LW_STAGE, zorder=1))
    ax.text(0.50, 0.154, "(c) Outputs & Health Impact", ha="center", va="center",
            fontsize=FS_STAGE, fontweight="bold", color=INK, zorder=2)

    br_x, br_w = 0.460, 0.510
    br_h = 0.044
    y_top, y_bot = 0.088, 0.028
    yc_top, yc_bot = y_top + br_h / 2, y_bot + br_h / 2
    yc_mid = 0.5 * (yc_top + yc_bot)

    src_x, src_w, src_h = 0.030, 0.340, 0.058
    src_y = yc_mid - src_h / 2
    draw_tile(src_x, src_y, src_w, src_h, r"1-km Daily & Annual $\mathbf{PM_{2.5}}$",
              fc=P1_FILL, ec=P1_LINE, lw=1.20, tc=P1_LINE, fs=11.0, tag_id="(c)_PM25_Field", min_pad_px=20)

    x_fork = 0.414
    ax.plot([src_x + src_w, x_fork], [yc_mid, yc_mid], color=LINE_DARK, lw=LW_ARROW, solid_capstyle="butt", zorder=5)
    ax.plot([x_fork, x_fork], [yc_bot, yc_top], color=LINE_DARK, lw=LW_ARROW, solid_capstyle="projecting", zorder=5)
    ortho_arrow(x_fork, yc_top, br_x, yc_top, color=LINE_DARK, lw=LW_ARROW)
    ortho_arrow(x_fork, yc_bot, br_x, yc_bot, color=LINE_DARK, lw=LW_ARROW)

    draw_tile(br_x, y_top, br_w, br_h, "Population-Weighted Exposure",
              fc="#FFFFFF", ec=LINE_DARK, lw=LW_BOX, tc=INK, fs=10.9, tag_id="(c)_PWE", min_pad_px=20)

    draw_tile(br_x, y_bot, br_w, br_h, "Long- and Short-Term Attributable Mortality",
              fc=P2_FILL, ec=P2_LINE, lw=1.00, tc=P2_LINE, fs=10.9, tag_id="(c)_Mortality", min_pad_px=20)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    print("=== Fig. 2 v2 文本框像素级留白校验 ===")
    for tag_id, rect, txt, min_pad in audited_boxes:
        rb = rect.get_window_extent(renderer)
        tb = txt.get_window_extent(renderer)
        pad_l, pad_r = tb.x0 - rb.x0, rb.x1 - tb.x1
        pad_b, pad_t = tb.y0 - rb.y0, rb.y1 - tb.y1
        print(f"  [{tag_id:24s}] L={pad_l:6.1f}px  R={pad_r:6.1f}px  T={pad_t:5.1f}px  B={pad_b:5.1f}px")
        assert min(pad_l, pad_r) >= min_pad, f"Horizontal crowding in {tag_id}: L={pad_l:.1f}, R={pad_r:.1f}"
        assert min(pad_t, pad_b) >= 5.0, f"Vertical crowding in {tag_id}: T={pad_t:.1f}, B={pad_b:.1f}"

    out_png = os.path.join(OUT_DIR, "Fig2_v2.png")
    out_pdf = os.path.join(OUT_DIR, "Fig2_v2.pdf")
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)

    im = Image.open(out_png)
    print(f"✅ 50_FIG2_V2_DONE | PNG={im.size[0]}x{im.size[1]} px @ {round(im.info.get('dpi',(0,0))[0])} DPI | PDF={os.path.getsize(out_pdf)/1024:.1f} KB")


if __name__ == "__main__":
    main()
