#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀58_重绘Fig8_v4.py
基于 ❀58 Fig. 8 v3 脚本修正 4 处排版缺陷，生成 Fig8_v4.png / Fig8_v4.pdf (600 DPI) 并归档封板：
1. 圆点与误差棒无遮挡：圆点严格水平居中于各柱体中心 (x = 0, 1, ...)，优化双轴等距量程使所有青色圆点与紫色误差棒竖线及上下端帽零重叠，误差棒上下伸出、端帽完整可见；
2. 纵轴刻度严格等间距：全图 7 条纵轴均采用固定等距刻度（消除 (d) 左轴原 -60,-40,-20,0,15 末端 15 的不等距问题）；
3. 标签碰撞自动检测与避让：内置全图可见 Text 元素 bbox 自动碰撞检测与位置/旋转自适应调整算法，确保任意两个文字元素 bbox 零重叠，且不碰圆点与误差棒；
4. 17 cm 缩印下上下标 >= 6 pt（600 DPI 下实际像素高 >= 33 px）：调整 matplotlib mathtext 上下标缩放因子 (SHRINK_FACTOR = 0.80) 并提升含上下标文本字号，画布严格锁定 17.0 cm (4016 px @ 600 DPI) 物理双栏宽度；
5. 全程只读锁库数据，不覆盖任何 v3 图件与脚本，自动校验并输出 v3 文件运行前后 SHA-256 与 v4 新文件 SHA-256。
"""
import glob, hashlib, json, os
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.80
if hasattr(matplotlib, "mathtext") and hasattr(matplotlib.mathtext, "SHRINK_FACTOR"):
    matplotlib.mathtext.SHRINK_FACTOR = 0.80

REPO_DIR = "/home/wangzonghan/1"
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
FIG_HIST_DIR = os.path.join(OUT_ROOT, "EP_Figures_600dpi")
SEALED_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "axes.linewidth": 0.78,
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


def sha256_of(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_existing(cands):
    for p in cands:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing required input among: {cands}")


def style_clean_ax(ax, fs_tick=7.8):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(0.78)
    ax.spines["bottom"].set_linewidth(0.78)
    ax.tick_params(axis="both", top=False, right=False, labelsize=fs_tick, length=2.8, width=0.75, colors="#111111", pad=2.5)


def fmt_signed_pct(val, nd=2):
    sign = "+" if val >= 0 else "\u2212"
    return f"{sign}{abs(val):.{nd}f}%"


def collect_visible_texts(fig):
    """Collect every actually rendered non-empty Text artist in the figure."""
    out = []
    seen = set()
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in seen or not t.get_visible():
            continue
        s = t.get_text().strip()
        if not s:
            continue
        seen.add(id(t))
        out.append(t)
    return out


def bboxes_overlap(b1, b2, pad=0.0):
    return (
        (b1.x0 - pad) < (b2.x1 + pad)
        and (b1.x1 + pad) > (b2.x0 - pad)
        and (b1.y0 - pad) < (b2.y1 + pad)
        and (b1.y1 + pad) > (b2.y0 - pad)
    )


def build_obstacle_bboxes(dot_specs, err_specs):
    """Build pixel-space bounding boxes for all circular markers and error-bar stems/caps."""
    obs = []
    for ax, xs, ys, ms_pt in dot_specs:
        r_px = (ms_pt / 2.0) * (ax.figure.dpi / 72.0) + 2.5
        for x, y in zip(xs, ys):
            cx, cy = ax.transData.transform((x, y))
            obs.append(("dot", Bbox.from_extents(cx - r_px, cy - r_px, cx + r_px, cy + r_px), (cx, cy, r_px - 2.5)))
    for ax, xs, mids, los, his, cap_pt in err_specs:
        cap_px = cap_pt * (ax.figure.dpi / 72.0) + 1.5
        stem_px = 2.5
        for x, m, lo, hi in zip(xs, mids, los, his):
            x_px, y_lo = ax.transData.transform((x, m - lo))
            _, y_hi = ax.transData.transform((x, m + hi))
            obs.append(("err_stem", Bbox.from_extents(x_px - stem_px, y_lo, x_px + stem_px, y_hi), None))
            obs.append(("err_cap_lo", Bbox.from_extents(x_px - cap_px, y_lo - 2.0, x_px + cap_px, y_lo + 2.0), None))
            obs.append(("err_cap_hi", Bbox.from_extents(x_px - cap_px, y_hi - 2.0, x_px + cap_px, y_hi + 2.0), None))
    return obs


def auto_resolve_text_collisions(fig, movable_items, tick_axes, dot_specs, err_specs):
    """
    Automatically detect and resolve any Text bbox collisions:
    1) Check adjacent x-tick labels on each axis; test 0 deg first, then rotate if AABB collision occurs.
    2) Check movable value labels against all other Text bboxes, circular markers, and error bars;
       shift along candidate pixel offsets if any overlap is detected.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for ax, rot_candidates in tick_axes:
        for rot in [0] + list(rot_candidates):
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(rot)
                if rot in (0, 90):
                    lbl.set_ha("center")
                    lbl.set_va("top")
                else:
                    lbl.set_ha("right")
                    lbl.set_va("top")
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            xt = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text().strip()]
            bbs = [t.get_window_extent(renderer) for t in xt]
            has_hit = False
            for i in range(len(bbs)):
                for j in range(i + 1, len(bbs)):
                    if bboxes_overlap(bbs[i], bbs[j], pad=1.5):
                        has_hit = True
                        break
                if has_hit:
                    break
            if not has_hit:
                break

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    obstacles = build_obstacle_bboxes(dot_specs, err_specs)

    cand_shifts_px = [(0, 0)]
    for dist in [8, 16, 24, 34, 46, 60, 76]:
        for dx, dy in [(0, dist), (0, -dist), (-dist, 0), (dist, 0),
                       (-dist, dist), (dist, dist), (-dist, -dist), (dist, -dist)]:
            cand_shifts_px.append((dx, dy))

    adjusted_count = 0
    for _pass in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        all_texts = collect_visible_texts(fig)
        text_bboxes = {id(t): t.get_window_extent(renderer) for t in all_texts}

        moved_in_pass = 0
        for item in movable_items:
            t_obj = item["artist"]
            ax = item["ax"]
            tid = id(t_obj)
            b_cur = text_bboxes[tid]
            ax_bb = ax.get_window_extent(renderer)

            def has_collision(bb):
                if bb.x0 < ax_bb.x0 + 2.0 or bb.x1 > ax_bb.x1 - 2.0:
                    return True
                for other in all_texts:
                    if id(other) == tid:
                        continue
                    if bboxes_overlap(bb, text_bboxes[id(other)], pad=1.5):
                        return True
                for _, obb, _ in obstacles:
                    if bboxes_overlap(bb, obb, pad=1.0):
                        return True
                return False

            if not has_collision(b_cur):
                continue

            orig_x, orig_y = t_obj.get_position()
            orig_px = ax.transData.transform((orig_x, orig_y))
            for dx_px, dy_px in cand_shifts_px[1:]:
                shifted_bb = Bbox.from_extents(
                    b_cur.x0 + dx_px, b_cur.y0 + dy_px,
                    b_cur.x1 + dx_px, b_cur.y1 + dy_px,
                )
                if not has_collision(shifted_bb):
                    new_data = ax.transData.inverted().transform((orig_px[0] + dx_px, orig_px[1] + dy_px))
                    t_obj.set_position((new_data[0], new_data[1]))
                    fig.canvas.draw()
                    renderer = fig.canvas.get_renderer()
                    text_bboxes[tid] = t_obj.get_window_extent(renderer)
                    adjusted_count += 1
                    moved_in_pass += 1
                    break
        if moved_in_pass == 0:
            break

    return adjusted_count


def measure_subscript_pixel_heights(scale_to_17cm, token_specs):
    """
    Measure actual rendered glyph ink pixel height at 600 DPI under 17.0 cm width scaling
    for every subscript/superscript expression used in Fig. 8 v4.
    """
    results = []
    for label_name, sub_expr, base_fs in token_specs:
        eff_fs = base_fs * scale_to_17cm
        eff_sub_pt = eff_fs * _mt.SHRINK_FACTOR
        f_tmp = plt.figure(figsize=(1.8, 0.55), dpi=600)
        f_tmp.patch.set_facecolor("white")
        f_tmp.text(0.15, 0.40, sub_expr, fontsize=eff_fs, fontfamily="serif")
        f_tmp.canvas.draw()
        buf = np.asarray(f_tmp.canvas.buffer_rgba())[:, :, :3]
        mask = (buf < 235).any(axis=2)
        rows = np.where(mask.any(axis=1))[0]
        ink_h_px = int(rows[-1] - rows[0] + 1) if len(rows) else 0
        plt.close(f_tmp)
        results.append({
            "element": label_name,
            "expr": sub_expr,
            "parent_pt_at_17cm": round(eff_fs, 2),
            "sub_pt_at_17cm": round(eff_sub_pt, 2),
            "ink_height_px_at_17cm_600dpi": ink_h_px,
        })
    return results


def main():
    os.makedirs(SEALED_DIR, exist_ok=True)
    os.makedirs(FIG_HIST_DIR, exist_ok=True)

    # 0. Record pre-run SHA-256 of all v3 script & figure files to prove zero overwrite
    v3_script_cands = sorted(glob.glob(os.path.join(REPO_DIR, "*58*v3*.py")))
    v3_script_path = v3_script_cands[0] if v3_script_cands else os.path.join(REPO_DIR, "❀58_重绘Fig8_v3_参数横轴独立圆点与17cm可读版_600dpi.py")
    v3_files = {
        os.path.basename(v3_script_path): v3_script_path,
        "Fig8_v3.png": os.path.join(FIG_HIST_DIR, "Fig8_v3.png"),
        "Fig8_v3.pdf": os.path.join(FIG_HIST_DIR, "Fig8_v3.pdf"),
        "Fig8_v3_17cm_preview.png": os.path.join(FIG_HIST_DIR, "Fig8_v3_17cm_preview.png"),
    }
    v3_sha_before = {k: sha256_of(p) for k, p in v3_files.items()}

    # 1. Load locked JSON report (read-only)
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

    # Exact 17.00 cm (4016 px @ 600 DPI) physical double-column canvas
    W_FIG = 4016.0 / 600.0
    H_FIG = 5.88
    fig = plt.figure(figsize=(W_FIG, H_FIG), dpi=600)
    fig.patch.set_facecolor("white")

    gs_top = gridspec.GridSpec(
        1, 2, left=0.098, right=0.934, top=0.962, bottom=0.618,
        width_ratios=[0.79, 1.21], wspace=0.36
    )
    gs_bot = gridspec.GridSpec(
        1, 2, left=0.095, right=0.980, top=0.422, bottom=0.148,
        width_ratios=[0.96, 1.14], wspace=0.28
    )

    halo = [pe.withStroke(linewidth=1.15, foreground="white")]
    movable_items = []

    # =========================================================================
    # (a) Long-term parameter & threshold sensitivity
    # =========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    style_clean_ax(ax_a, fs_tick=7.8)
    lt_keys = ["s1_c0_0", "s1_c0_5", "s2_c0_5"]
    lt_xlabels = [
        "HR$_{10}$=1.11\n$C_0$=0",
        "HR$_{\\mathbf{10}}$=1.11\n$\\boldsymbol{C}_{\\mathbf{0}}$=5",
        "HR$_{10}$=1.08\n$C_0$=5",
    ]

    lt_diffs = [lt_sec[k]["mid"]["domain_H_minus_D"] for k in lt_keys]
    lt_rels = [lt_sec[k]["mid"]["rel_diff_pct"] for k in lt_keys]
    lt_err_lo = [lt_diffs[i] - lt_sec[lt_keys[i]]["low"]["domain_H_minus_D"] for i in range(3)]
    lt_err_hi = [lt_sec[lt_keys[i]]["high"]["domain_H_minus_D"] - lt_diffs[i] for i in range(3)]

    xa = np.arange(3, dtype=float)
    wa = 0.45
    b_diff = ax_a.bar(
        xa, lt_diffs, width=wa, color=C_DIFF, edgecolor=E_DIFF, lw=0.78,
        yerr=[lt_err_lo, lt_err_hi],
        error_kw=dict(ecolor=PURPLE_AX, lw=0.90, capsize=2.8, capthick=0.85),
        zorder=3,
    )
    for i, (ad, hi_e) in enumerate(zip(lt_diffs, lt_err_hi)):
        t_val = ax_a.text(
            xa[i], ad + hi_e + 750, f"+{ad:,.0f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PURPLE_AX, zorder=5
        )
        movable_items.append({"artist": t_val, "ax": ax_a})

    ax_a.spines["left"].set_color(PURPLE_AX)
    ax_a.spines["left"].set_linewidth(0.95)
    ax_a.tick_params(axis="y", colors=PURPLE_AX, labelsize=7.8, width=0.82)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(lt_xlabels, fontsize=8.5, linespacing=1.18)
    ax_a.get_xticklabels()[1].set_fontweight("bold")
    ax_a.set_xlim(-0.54, 2.54)
    ax_a.set_ylim(0, 30000)
    ax_a.set_yticks([0, 10000, 20000, 30000])
    ax_a.set_yticklabels(["0", "10,000", "20,000", "30,000"])
    ax_a.set_ylabel("Long-term H \u2212 D (deaths)", fontsize=8.4, color=PURPLE_AX, fontweight="bold", labelpad=3.0)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.spines["right"].set_color(TEAL_AX)
    ax_a2.spines["right"].set_linewidth(0.95)
    ax_a2.tick_params(axis="x", bottom=False, top=False, labelbottom=False, labeltop=False)
    ax_a2.tick_params(axis="y", top=False, right=True, labelsize=7.8, colors=TEAL_AX, length=2.8, width=0.82)
    ax_a2.plot(
        xa, lt_rels, linestyle="none", marker="o", markersize=5.6,
        markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.70, zorder=6
    )
    for i, rp in enumerate(lt_rels):
        t_rp = ax_a2.text(
            xa[i], rp - 0.72, f"+{rp:.2f}%",
            ha="center", va="top", fontsize=7.6, fontweight="bold",
            color=TEAL_AX, path_effects=halo, zorder=7
        )
        movable_items.append({"artist": t_rp, "ax": ax_a2})
    ax_a2.set_ylim(0, 12.0)
    ax_a2.set_yticks([0, 4, 8, 12])
    ax_a2.set_ylabel("Relative difference (%)", fontsize=8.4, color=TEAL_AX, fontweight="bold", labelpad=3.5)

    # =========================================================================
    # (b) Short-term parameter & threshold sensitivity (lag 0-1)
    # =========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
    style_clean_ax(ax_b, fs_tick=7.8)
    st_keys = ["s3_c0_0", "s3_c0_15", "s4_c0_15", "s3_c0_75"]
    st_xlabels = [
        "ER$_{10}$=0.41%\n$C_0$=0",
        "ER$_{\\mathbf{10}}$=0.41%\n$\\boldsymbol{C}_{\\mathbf{0}}$=15",
        "ER$_{10}$=0.22%\n$C_0$=15",
        "ER$_{10}$=0.41%\n$C_0$=75",
    ]

    st_diffs = [st_sec[k]["mid"]["domain_H_minus_D"] for k in st_keys]
    st_rels = [st_sec[k]["mid"]["rel_diff_pct"] for k in st_keys]
    st_err_lo = [st_diffs[i] - st_sec[st_keys[i]]["low"]["domain_H_minus_D"] for i in range(4)]
    st_err_hi = [st_sec[st_keys[i]]["high"]["domain_H_minus_D"] - st_diffs[i] for i in range(4)]

    xb = np.arange(4, dtype=float)
    wb = 0.45
    ax_b.bar(
        xb, st_diffs, width=wb, color=C_DIFF, edgecolor=E_DIFF, lw=0.78,
        yerr=[st_err_lo, st_err_hi],
        error_kw=dict(ecolor=PURPLE_AX, lw=0.90, capsize=2.8, capthick=0.85),
        zorder=3,
    )
    for i, (ad, hi_e) in enumerate(zip(st_diffs, st_err_hi)):
        y_off = 36 if i < 3 else 44
        t_val = ax_b.text(
            xb[i], ad + hi_e + y_off, f"+{ad:,.0f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PURPLE_AX, zorder=5
        )
        movable_items.append({"artist": t_val, "ax": ax_b})

    ax_b.spines["left"].set_color(PURPLE_AX)
    ax_b.spines["left"].set_linewidth(0.95)
    ax_b.tick_params(axis="y", colors=PURPLE_AX, labelsize=7.8, width=0.82)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(st_xlabels, fontsize=8.5, linespacing=1.18)
    ax_b.get_xticklabels()[1].set_fontweight("bold")
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(0, 1600)
    ax_b.set_yticks([0, 400, 800, 1200, 1600])
    ax_b.set_yticklabels(["0", "400", "800", "1,200", "1,600"])
    ax_b.set_ylabel("Short-term H \u2212 D (deaths)", fontsize=8.4, color=PURPLE_AX, fontweight="bold", labelpad=3.0)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.spines["right"].set_color(TEAL_AX)
    ax_b2.spines["right"].set_linewidth(0.95)
    ax_b2.tick_params(axis="x", bottom=False, top=False, labelbottom=False, labeltop=False)
    ax_b2.tick_params(axis="y", top=False, right=True, labelsize=7.8, colors=TEAL_AX, length=2.8, width=0.82)
    ax_b2.plot(
        xb, st_rels, linestyle="none", marker="o", markersize=5.6,
        markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.70, zorder=6
    )
    b_rel_coords = [
        (xb[0], st_rels[0] + 1.55, "bottom"),
        (xb[1], st_rels[1] - 1.55, "top"),
        (xb[2], st_rels[2] - 1.55, "top"),
        (xb[3], st_rels[3] + 1.55, "bottom"),
    ]
    for rp, (tx, ty, va_m) in zip(st_rels, b_rel_coords):
        t_rp = ax_b2.text(
            tx, ty, f"+{rp:.2f}%",
            ha="center", va=va_m, fontsize=7.6, fontweight="bold",
            color=TEAL_AX, path_effects=halo, zorder=7
        )
        movable_items.append({"artist": t_rp, "ax": ax_b2})
    ax_b2.set_ylim(0, 32.0)
    ax_b2.set_yticks([0, 8, 16, 24, 32])
    ax_b2.set_ylabel("Relative difference (%)", fontsize=8.4, color=TEAL_AX, fontweight="bold", labelpad=3.5)

    # =========================================================================
    # (c) Monthly short-term attributable deaths (Suite 3, C0 = 15)
    # =========================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    style_clean_ax(ax_c, fs_tick=7.5)
    xm = np.arange(12, dtype=float)
    wm = 0.37
    b_h = ax_c.bar(xm - wm / 2, mon_h, width=wm, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.68, zorder=3)
    b_d = ax_c.bar(xm + wm / 2, mon_d, width=wm, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.68, zorder=3)
    mon_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(mon_labels, fontsize=7.0)
    ax_c.set_xlim(-0.62, 11.62)
    ax_c.set_ylim(0, 4000)
    ax_c.set_yticks([0, 1000, 2000, 3000, 4000])
    ax_c.set_yticklabels(["0", "1,000", "2,000", "3,000", "4,000"])
    ax_c.set_ylabel("Monthly short-term deaths", fontsize=8.4, labelpad=3.0, color="#111111")
    ax_c.set_xlabel("Month in 2025 (ER$_{10}$=0.41%, $C_0$=15 $\\mathrm{\\mu g/m^3}$)", fontsize=8.5, labelpad=4.5, color="#111111")

    # =========================================================================
    # (d) Station observation AF benchmark (Left: AF bias vs. observed AF; Right: AF H-D regime share)
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0, 1], width_ratios=[1.26, 0.94], wspace=0.38)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    style_clean_ax(ax_d1, fs_tick=7.5)
    lt40_af = st44["LongTerm_Suite1_Annual_AF"]["FullYear_40_Stations_ge300d"]
    st15_af = st44["ShortTerm_Suite3_Lag01_SumAF"]["C0_15"]["af"]
    st75_af = st44["ShortTerm_Suite3_Lag01_SumAF"]["C0_75"]["af"]

    h_af_bias = [lt40_af["H_vs_Obs_rel_pct"], st15_af["H_vs_Obs_pct"], st75_af["H_vs_Obs_pct"]]
    d_af_bias = [lt40_af["D_vs_Obs_rel_pct"], st15_af["D_vs_Obs_pct"], st75_af["D_vs_Obs_pct"]]
    h_af_ci = [lt40_af["H_vs_Obs_rel_CI95"], st15_af["H_vs_Obs_pct_CI95"], st75_af["H_vs_Obs_pct_CI95"]]
    d_af_ci = [lt40_af["D_vs_Obs_rel_CI95"], st15_af["D_vs_Obs_pct_CI95"], st75_af["D_vs_Obs_pct_CI95"]]

    h_err = [[h_af_bias[i] - h_af_ci[i][0] for i in range(3)], [h_af_ci[i][1] - h_af_bias[i] for i in range(3)]]
    d_err = [[d_af_bias[i] - d_af_ci[i][0] for i in range(3)], [d_af_ci[i][1] - d_af_bias[i] for i in range(3)]]

    xd = np.arange(3, dtype=float) * 1.22
    wd = 0.36
    ax_d1.axhline(0.0, color="#555555", lw=0.72, ls="--", zorder=2)
    ax_d1.bar(
        xd - wd / 2, h_af_bias, width=wd, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.72,
        yerr=h_err, error_kw=dict(ecolor="#222222", lw=0.80, capsize=2.2, capthick=0.75), zorder=3
    )
    ax_d1.bar(
        xd + wd / 2, d_af_bias, width=wd, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.72,
        yerr=d_err, error_kw=dict(ecolor="#222222", lw=0.80, capsize=2.2, capthick=0.75), zorder=3
    )

    d1_ann_specs = [
        (xd[0] - wd / 2 + 0.04, h_af_ci[0][1] + 2.4, fmt_signed_pct(h_af_bias[0], 2), "bottom", "#1F4E79"),
        (xd[0] + wd / 2 + 0.04, d_af_ci[0][0] - 2.6, fmt_signed_pct(d_af_bias[0], 2), "top", "#9E3B52"),
        (xd[1] - wd / 2 + 0.01, h_af_ci[1][1] + 2.4, fmt_signed_pct(h_af_bias[1], 2), "bottom", "#1F4E79"),
        (xd[1] + wd / 2 + 0.05, d_af_ci[1][0] - 2.6, fmt_signed_pct(d_af_bias[1], 2), "top", "#9E3B52"),
        (xd[2] - wd / 2 - 0.10, h_af_ci[2][0] - 2.2, fmt_signed_pct(h_af_bias[2], 2), "top", "#1F4E79"),
        (xd[2] + wd / 2 + 0.04, d_af_ci[2][0] - 8.2, fmt_signed_pct(d_af_bias[2], 2), "top", "#9E3B52"),
    ]
    for tx, ty, s_lbl, va_m, col in d1_ann_specs:
        t_d = ax_d1.text(tx, ty, s_lbl, ha="center", va=va_m, fontsize=7.1, fontweight="bold", color=col, zorder=5)
        movable_items.append({"artist": t_d, "ax": ax_d1})

    ax_d1.set_xticks(xd)
    ax_d1.set_xticklabels(["LT\n($C_0$=5)", "ST\n($C_0$=15)", "ST\n($C_0$=75)"], fontsize=8.4, linespacing=1.16)
    ax_d1.set_xlim(-0.68, xd[-1] + 0.74)
    ax_d1.set_ylim(-80, 20)
    ax_d1.set_yticks([-80, -60, -40, -20, 0, 20])
    ax_d1.set_ylabel("AF bias vs. observed AF (%)", fontsize=8.3, labelpad=2.5, color="#111111")

    style_clean_ax(ax_d2, fs_tick=7.5)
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

    xd2 = np.array([0.0, 1.16])
    ws = 0.50
    p_cl = ax_d2.bar(xd2[0], c15_clean, width=ws, color=C_R_CLEAN, edgecolor=E_R_CLEAN, lw=0.72, label="<35", zorder=3)
    p_md = ax_d2.bar(xd2[0], c15_mod, width=ws, bottom=c15_clean, color=C_R_MOD, edgecolor=E_R_MOD, lw=0.72, label="35\u201375", zorder=3)
    p_hi = ax_d2.bar(xd2[0], c15_high, width=ws, bottom=c15_clean + c15_mod, color=C_R_HIGH, edgecolor=E_R_HIGH, lw=0.72, label="\u226575", zorder=3)

    p_cb = ax_d2.bar(xd2[1], c75_comb, width=ws, color=C_R_COMB, edgecolor=E_R_COMB, lw=0.72, hatch="///", label="<75 (combined)", zorder=3)
    ax_d2.bar(xd2[1], c75_high, width=ws, bottom=c75_comb, color=C_R_HIGH, edgecolor=E_R_HIGH, lw=0.72, zorder=3)

    ax_d2.text(xd2[0], c15_clean / 2, f"{c15_clean:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#234220", zorder=5)
    ax_d2.text(xd2[0], c15_clean + c15_mod / 2, f"{c15_mod:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#694105", zorder=5)
    ax_d2.text(xd2[0], c15_clean + c15_mod + c15_high / 2, f"{c15_high:.1f}%", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#6B1515", zorder=5)

    ax_d2.text(xd2[1], c75_comb / 2, f"{c75_comb:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#253E54", path_effects=halo, zorder=5)
    ax_d2.text(xd2[1], c75_comb + c75_high / 2, f"{c75_high:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#6B1515", zorder=5)

    ax_d2.set_xticks(xd2)
    ax_d2.set_xticklabels(["ST\n($C_0$=15)", "ST\n($C_0$=75)"], fontsize=8.4, linespacing=1.16)
    ax_d2.set_xlim(-0.62, xd2[1] + 0.62)
    ax_d2.set_ylim(0, 105)
    ax_d2.set_yticks([0, 25, 50, 75, 100])
    ax_d2.set_ylabel("Share of AF H \u2212 D (%)", fontsize=8.3, labelpad=2.5, color="#111111")

    leg_d = ax_d2.legend(
        handles=[p_cl, p_md, p_hi, p_cb],
        title="Observed daily PM$_{2.5}$ ($\\mathrm{\\mu g/m^3}$)",
        title_fontsize=8.5,
        loc="lower center", bbox_to_anchor=(0.28, 1.02),
        ncol=2, frameon=False, fontsize=7.4,
        handlelength=1.35, handleheight=0.95, handletextpad=0.35, columnspacing=0.80, labelspacing=0.38,
    )
    leg_d.get_title().set_fontweight("bold")
    leg_d.get_title().set_color("#222222")

    pa, pb = ax_a.get_position(), ax_b.get_position()
    pc = ax_c.get_position()
    pd1, pd2 = ax_d1.get_position(), ax_d2.get_position()

    y_top_lbl = pa.y0 - 0.078
    fig.text(0.5 * (pa.x0 + pa.x1), y_top_lbl, "(a)", fontsize=9.8, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pb.x0 + pb.x1), y_top_lbl, "(b)", fontsize=9.8, fontweight="bold", ha="center", va="top", color="#111111")

    y_bot_lbl = pc.y0 - 0.082
    fig.text(0.5 * (pc.x0 + pc.x1), y_bot_lbl, "(c)", fontsize=9.8, fontweight="bold", ha="center", va="top", color="#111111")
    fig.text(0.5 * (pd1.x0 + pd2.x1), y_bot_lbl, "(d)", fontsize=9.8, fontweight="bold", ha="center", va="top", color="#111111")

    pt_rel_handle = Line2D(
        [], [], linestyle="none", marker="o", markersize=5.8,
        markerfacecolor=TEAL_AX, markeredgecolor="white", markeredgewidth=0.70
    )
    leg = fig.legend(
        handles=[b_h, b_d, b_diff, pt_rel_handle],
        labels=[
            "Hourly-to-daily (H)",
            "Direct daily (D)",
            "Pathway difference (H \u2212 D)",
            "Relative difference, (H \u2212 D)/D",
        ],
        loc="lower center", bbox_to_anchor=(0.50, 0.008), ncol=4, frameon=False,
        fontsize=7.7, handlelength=1.65, handleheight=0.98, handletextpad=0.38, columnspacing=1.05,
    )
    leg.get_texts()[2].set_color(PURPLE_AX)
    leg.get_texts()[2].set_fontweight("bold")
    leg.get_texts()[3].set_color(TEAL_AX)
    leg.get_texts()[3].set_fontweight("bold")

    # =========================================================================
    # Automatic Collision Detection & Resolution
    # =========================================================================
    dot_specs = [
        (ax_a2, xa, lt_rels, 5.6),
        (ax_b2, xb, st_rels, 5.6),
    ]
    err_specs = [
        (ax_a, xa, lt_diffs, lt_err_lo, lt_err_hi, 2.8),
        (ax_b, xb, st_diffs, st_err_lo, st_err_hi, 2.8),
        (ax_d1, xd - wd / 2, h_af_bias, h_err[0], h_err[1], 2.2),
        (ax_d1, xd + wd / 2, d_af_bias, d_err[0], d_err[1], 2.2),
    ]
    tick_axes = [
        (ax_a, [90]),
        (ax_b, [90]),
        (ax_c, [90]),
        (ax_d1, [90]),
        (ax_d2, [90]),
    ]
    n_auto_adjusted = auto_resolve_text_collisions(fig, movable_items, tick_axes, dot_specs, err_specs)

    # Save exact 17.00 cm (4016 px @ 600 DPI) PNG + vector PDF into EP_Sealed_Final_Figures_600dpi/
    sealed_png = os.path.join(SEALED_DIR, "Fig8_v4.png")
    sealed_pdf = os.path.join(SEALED_DIR, "Fig8_v4.pdf")
    fig.savefig(sealed_png, dpi=600, facecolor="white")
    fig.savefig(sealed_pdf, format="pdf", facecolor="white")

    # Generate 17.0 cm width preview image (150 DPI, 1004 px wide, matching v3 preview spec)
    prev_17cm_path = os.path.join(FIG_HIST_DIR, "Fig8_v4_17cm_preview.png")
    im = Image.open(sealed_png)
    w_17_prev = int(round((17.0 / 2.54) * 150))
    h_17_prev = int(round(im.size[1] * (w_17_prev / im.size[0])))
    im.resize((w_17_prev, h_17_prev), Image.Resampling.LANCZOS).save(prev_17cm_path, dpi=(150, 150))

    # =========================================================================
    # Quantitative Post-Render Verification (All 4 Checks + SHA-256 Proofs)
    # =========================================================================
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Check 1: Subscript/Superscript pixel heights at 17.0 cm (600 DPI) >= 33 px & >= 6.0 pt
    tight_w_in = im.size[0] / 600.0
    scale_to_17cm = (17.0 / 2.54) / tight_w_in
    token_specs = [
        ("(a) x-tick HR_10 / C_0", r"$_{10}$", 8.5),
        ("(b) x-tick ER_10 / C_0", r"$_{10}$", 8.5),
        ("(c) x-label ER_10 / C_0 / ug/m^3", r"$^3$", 8.5),
        ("(d) x-tick C_0", r"$_0$", 8.4),
        ("(d) legend PM_2.5 / ug/m^3", r"$_{2.5}$", 8.5),
    ]
    sub_checks = measure_subscript_pixel_heights(scale_to_17cm, token_specs)
    min_sub_px = min(x["ink_height_px_at_17cm_600dpi"] for x in sub_checks)
    min_sub_pt = min(x["sub_pt_at_17cm"] for x in sub_checks)
    assert min_sub_px >= 33, f"Subscript height < 33 px: {sub_checks}"
    assert min_sub_pt >= 6.0, f"Subscript pt < 6.0 pt: {sub_checks}"

    # Check 2: Y-axis tick uniform spacing across all 7 vertical axes
    y_axes_list = [
        ("(a) left", ax_a),
        ("(a) right", ax_a2),
        ("(b) left", ax_b),
        ("(b) right", ax_b2),
        ("(c) left", ax_c),
        ("(d) left", ax_d1),
        ("(d) right", ax_d2),
    ]
    ytick_checks = []
    for name, ax_i in y_axes_list:
        yt = np.array(ax_i.get_yticks(), dtype=float)
        diffs = np.diff(yt)
        px_y = np.array([ax_i.transData.transform((0, v))[1] for v in yt])
        px_diffs = np.diff(px_y)
        max_dev_data = float(np.max(np.abs(diffs - diffs[0])))
        max_dev_px = float(np.max(np.abs(px_diffs - px_diffs[0])))
        assert max_dev_data < 1e-9 and max_dev_px < 1e-4, f"Non-uniform yticks on {name}: {yt}"
        ytick_checks.append({
            "axis": name,
            "ticks": [float(v) for v in yt],
            "step_data": float(diffs[0]),
            "step_px": round(float(px_diffs[0]), 2),
            "max_dev_px": round(max_dev_px, 6),
        })

    # Check 3: Zero bbox overlap between ANY pair of visible Text elements in the entire figure
    all_texts = collect_visible_texts(fig)
    all_bbs = [(t.get_text().replace("\n", " / "), t.get_window_extent(renderer)) for t in all_texts]
    overlaps = []
    min_pair_gap = 1e9
    for i in range(len(all_bbs)):
        s1, b1 = all_bbs[i]
        assert b1.x0 >= 1.0 and b1.y0 >= 1.0 and b1.x1 <= im.size[0] - 1.0 and b1.y1 <= im.size[1] - 1.0, (
            f"Text {s1!r} clipped at canvas boundary: {b1}"
        )
        for j in range(i + 1, len(all_bbs)):
            s2, b2 = all_bbs[j]
            if bboxes_overlap(b1, b2, pad=0.0):
                overlaps.append((s1, s2, b1, b2))
            else:
                dx = max(0.0, b1.x0 - b2.x1, b2.x0 - b1.x1)
                dy = max(0.0, b1.y0 - b2.y1, b2.y0 - b1.y1)
                gap = float(np.hypot(dx, dy))
                if gap < min_pair_gap:
                    min_pair_gap = gap
    assert len(overlaps) == 0, f"Found {len(overlaps)} overlapping text pairs: {overlaps}"

    # Check 4: Dots centered & zero occlusion between circular dots and error bars
    dot_err_checks = []
    for p_name, ax_bar, ax_dot, xs, mids, los, his, rels in [
        ("(a)", ax_a, ax_a2, xa, lt_diffs, lt_err_lo, lt_err_hi, lt_rels),
        ("(b)", ax_b, ax_b2, xb, st_diffs, st_err_lo, st_err_hi, st_rels),
    ]:
        r_px = (5.6 / 2.0) * (600.0 / 72.0) + 0.70 * (600.0 / 72.0)
        for idx, (x_v, m_v, lo_v, hi_v, r_v) in enumerate(zip(xs, mids, los, his, rels)):
            bx_px, y_lo_px = ax_bar.transData.transform((x_v, m_v - lo_v))
            _, y_hi_px = ax_bar.transData.transform((x_v, m_v + hi_v))
            dx_px, dy_px = ax_dot.transData.transform((x_v, r_v))
            horiz_offset_px = abs(dx_px - bx_px)
            if dy_px + r_px < y_lo_px:
                vert_clear_px = y_lo_px - (dy_px + r_px)
            elif dy_px - r_px > y_hi_px:
                vert_clear_px = (dy_px - r_px) - y_hi_px
            else:
                vert_clear_px = -1.0
            assert horiz_offset_px < 1e-4, f"Dot not centered in {p_name} col {idx}: offset={horiz_offset_px}"
            assert vert_clear_px > 20.0, f"Dot overlaps/too close to error bar in {p_name} col {idx}: clear={vert_clear_px}"
            dot_err_checks.append({
                "panel": p_name,
                "col": idx,
                "horiz_center_offset_px": round(float(horiz_offset_px), 4),
                "vertical_clearance_to_errorbar_px": round(float(vert_clear_px), 2),
            })

    plt.close(fig)

    # Check 5: Verify v3 files SHA-256 unchanged (BEFORE == AFTER) and report v4 SHA-256
    v3_sha_after = {k: sha256_of(p) for k, p in v3_files.items()}
    for k in v3_files:
        assert v3_sha_before[k] is not None, f"Missing v3 file on server: {v3_files[k]}"
        assert v3_sha_before[k] == v3_sha_after[k], f"v3 file {k} changed! {v3_sha_before[k]} != {v3_sha_after[k]}"

    this_script_path = os.path.abspath(__file__)
    v4_shas = {
        "❀58_重绘Fig8_v4.py": sha256_of(this_script_path),
        "EP_Sealed_Final_Figures_600dpi/Fig8_v4.png": sha256_of(sealed_png),
        "EP_Sealed_Final_Figures_600dpi/Fig8_v4.pdf": sha256_of(sealed_pdf),
        "EP_Figures_600dpi/Fig8_v4_17cm_preview.png": sha256_of(prev_17cm_path),
    }

    print("=" * 78)
    print("Fig. 8 v4 排版修正与封板核验报告 (600 DPI)")
    print("=" * 78)
    print(f"封板输出目录   : {SEALED_DIR}")
    print(f"17cm预览图路径 : {prev_17cm_path} ({w_17_prev} x {h_17_prev} px @ 150 DPI)")
    print(f"主图物理尺寸   : {im.size[0]} x {im.size[1]} px @ 600 DPI ({tight_w_in * 2.54:.2f} cm x {im.size[1]/600*2.54:.2f} cm)")
    print(f"17cm 缩放比例  : {scale_to_17cm:.4f}x")
    print("\n1. [核验通过] 上下标字号与像素高 (目标: 17cm 下 >= 6.0 pt 且 600 DPI 像素高 >= 33 px):")
    for row in sub_checks:
        print(f"   - {row['element']:32s}: {row['sub_pt_at_17cm']:.2f} pt | 像素高 = {row['ink_height_px_at_17cm_600dpi']} px (>= 33 px ✅)")
    print(f"   => 全图最小上下标 = {min_sub_pt:.2f} pt，最小像素高 = {min_sub_px} px ✅")

    print("\n2. [核验通过] 全图 7 条纵轴刻度间距均匀性 (目标: 严格等距，误差 = 0):")
    for row in ytick_checks:
        print(f"   - {row['axis']:10s}: ticks={row['ticks']} | 步长={row['step_data']} ({row['step_px']} px) | 最大偏差={row['max_dev_px']} px ✅")

    print("\n3. [核验通过] 全图任意两个文字元素 bbox 无重叠:")
    print(f"   - 检测可见文字对象总数: {len(all_bbs)} 个 | 自动微调避让: {n_auto_adjusted} 处")
    print(f"   - 重叠文字对数量      : {len(overlaps)} 对 (最小文字 bbox 净间距 = {min_pair_gap:.2f} px) ✅")

    print("\n4. [核验通过] 圆点严格居中且与误差棒无遮挡 (端帽完整可见):")
    for row in dot_err_checks:
        print(f"   - {row['panel']} 第 {row['col']+1} 柱: 水平居中偏差 = {row['horiz_center_offset_px']} px | 距误差棒端帽垂直净距 = {row['vertical_clearance_to_errorbar_px']} px ✅")

    print("\n5. [SHA-256] 新生成 v4 文件:")
    for k, v in v4_shas.items():
        print(f"   - {k:44s}: {v}")

    print("\n6. [SHA-256] 原有 v3 文件改动前后对比 (证明 100% 未被覆盖):")
    for k in v3_files:
        print(f"   - {k}")
        print(f"     改动前: {v3_sha_before[k]}")
        print(f"     改动后: {v3_sha_after[k]} (完全一致={v3_sha_before[k] == v3_sha_after[k]} ✅)")
    print("=" * 78)


if __name__ == "__main__":
    main()
