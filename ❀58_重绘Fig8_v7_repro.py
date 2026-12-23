#!/home/wangzonghan/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
❀58_重绘Fig8_v7_repro.py
Fig. 8 v7 兼容新历史归档路径的独立复现入口脚本：
  - 保留原脚本 /home/wangzonghan/1/❀58_重绘Fig8_v7.py 及其原始 SHA-256 (4bc1ffec...) 完全不改动。
  - 解决原脚本第 43、358–359 行在旧版 Fig8_v4.png/pdf 移出封板目录后无法在原路径定位的问题：
    自动按优先级检索独立历史归档目录 EP_BaseFix_Outputs/EP_Historical_Versions_Archive/Fig8_v4_from_Sealed/
    （兼容旧路径回退），强制校验旧版 Fig8_v4.png/pdf 存在且 SHA-256 与迁移前完全一致。
  - 默认输出至隔离目录（--out-dir，默认 /tmp/fig8_v7_repro_isolated），严禁写入或覆盖
    EP_Sealed_Final_Figures_600dpi/ 正式封板目录或 EP_Figures_600dpi/ 候选目录。
"""
import argparse, hashlib, os, runpy, tempfile
import numpy as np
from PIL import Image

REPO_DIR = os.environ.get("EP_REPO_DIR_OVERRIDE", "/home/wangzonghan/1")
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
SEALED_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")
HIST_V4_DIR = os.path.join(OUT_ROOT, "EP_Historical_Versions_Archive", "Fig8_v4_from_Sealed")
ORIG_SCRIPT = os.path.join(REPO_DIR, "❀58_重绘Fig8_v7.py")

EXPECTED_ORIG_SCRIPT_SHA = "4bc1ffecf98c311f3af56f5c4dd1208becddd9524422c0c12eb09ac27f4001fb"
EXPECTED_V4_PNG_SHA = "f91aa3ffb511292d792ae24a998be767e891440b716a84df17a2f796d2925bf5"
EXPECTED_V4_PDF_SHA = "7b5e6d14573878ab0ae90f49f5919085610174fa2b675bea231d2acb46f63d63"
EXPECTED_SEALED_FIG8_PNG_SHA = "811db36ac367dcd7ebb8be30d235ff0b9e8575621eaad659bb222f39cf0d3da5"


def sha256_of(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def locate_v4_dir():
    for d in [HIST_V4_DIR, os.path.join(OUT_ROOT, "EP_Figures_600dpi"), SEALED_DIR]:
        p_png = os.path.join(d, "Fig8_v4.png")
        p_pdf = os.path.join(d, "Fig8_v4.pdf")
        if os.path.isfile(p_png) and os.path.isfile(p_pdf):
            return d, p_png, p_pdf
    raise FileNotFoundError(
        f"Cannot locate Fig8_v4.png/pdf in {HIST_V4_DIR} or fallback directories!"
    )


def main():
    ap = argparse.ArgumentParser(description="Isolated reproducibility runner for Fig. 8 v7")
    ap.add_argument(
        "--out-dir",
        default="/tmp/fig8_v7_repro_isolated",
        help="Isolated output directory (must NOT be EP_Sealed_Final_Figures_600dpi or EP_Figures_600dpi)",
    )
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    if os.path.abspath(SEALED_DIR) == out_dir:
        raise ValueError("Refusing to write into EP_Sealed_Final_Figures_600dpi!")
    if os.path.abspath(os.path.join(OUT_ROOT, "EP_Figures_600dpi")) == out_dir:
        raise ValueError("Refusing to overwrite candidate directory EP_Figures_600dpi; pass an isolated --out-dir!")

    orig_sha_before = sha256_of(ORIG_SCRIPT)
    assert orig_sha_before == EXPECTED_ORIG_SCRIPT_SHA, (
        f"Original ❀58_重绘Fig8_v7.py SHA-256 mismatch: {orig_sha_before}"
    )

    sealed_before = {}
    if os.path.isdir(SEALED_DIR):
        for fn in sorted(os.listdir(SEALED_DIR)):
            fp = os.path.join(SEALED_DIR, fn)
            if os.path.isfile(fp):
                sealed_before[fn] = sha256_of(fp)

    v4_dir, v4_png, v4_pdf = locate_v4_dir()
    assert sha256_of(v4_png) == EXPECTED_V4_PNG_SHA, f"Fig8_v4.png SHA-256 mismatch at {v4_png}!"
    assert sha256_of(v4_pdf) == EXPECTED_V4_PDF_SHA, f"Fig8_v4.pdf SHA-256 mismatch at {v4_pdf}!"

    os.makedirs(out_dir, exist_ok=True)
    with open(ORIG_SCRIPT, "r", encoding="utf-8") as f:
        code = f.read()

    # Redirect FIG_DIR to isolated out_dir and V4_DIR to located historical Fig8_v4 archive directory
    real_cand_dir = os.path.join(OUT_ROOT, "EP_Figures_600dpi")
    code_patched = (
        code.replace('REPO_DIR = "/home/wangzonghan/1"', f"REPO_DIR = {REPO_DIR!r}", 1)
        .replace('FIG_DIR = os.path.join(OUT_ROOT, "EP_Figures_600dpi")', f"FIG_DIR = {out_dir!r}", 1)
        .replace('V4_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")', f"V4_DIR = {v4_dir!r}", 1)
        .replace('os.path.join(FIG_DIR, "Fig8_v4_17cm_preview.png")', f'os.path.join({real_cand_dir!r}, "Fig8_v4_17cm_preview.png")')
        .replace('os.path.join(FIG_DIR, "Fig8_v5', f'os.path.join({real_cand_dir!r}, "Fig8_v5')
        .replace('os.path.join(FIG_DIR, "Fig8_v6', f'os.path.join({real_cand_dir!r}, "Fig8_v6')
    )

    with tempfile.NamedTemporaryFile("w", suffix="_fig8_v7_repro_exec.py", encoding="utf-8", delete=False) as tf:
        tf.write(code_patched)
        tmp_exec = tf.name

    try:
        runpy.run_path(tmp_exec, run_name="__main__")
    finally:
        if os.path.exists(tmp_exec):
            os.remove(tmp_exec)

    repro_png = os.path.join(out_dir, "Fig8_v7.png")
    repro_pdf = os.path.join(out_dir, "Fig8_v7.pdf")
    assert os.path.isfile(repro_png) and os.path.isfile(repro_pdf), "Reproduced Fig8_v7.png/pdf missing!"
    repro_png_sha = sha256_of(repro_png)
    orig_sha_after = sha256_of(ORIG_SCRIPT)
    assert orig_sha_after == EXPECTED_ORIG_SCRIPT_SHA, "Original ❀58_重绘Fig8_v7.py was modified!"

    if os.path.isdir(SEALED_DIR):
        sealed_after = {
            fn: sha256_of(os.path.join(SEALED_DIR, fn))
            for fn in sorted(os.listdir(SEALED_DIR))
            if os.path.isfile(os.path.join(SEALED_DIR, fn))
        }
        assert sealed_before == sealed_after, "EP_Sealed_Final_Figures_600dpi was modified during repro!"

    sealed_fig8_png = os.path.join(SEALED_DIR, "Fig8.png")
    pixel_exact = False
    if os.path.isfile(sealed_fig8_png):
        pixel_exact = bool(np.array_equal(np.asarray(Image.open(repro_png)), np.asarray(Image.open(sealed_fig8_png))))

    print(f"[REPRO VERIFIED] Located Fig8_v4.png/pdf at: {v4_dir}")
    print(f"[REPRO VERIFIED] Fig8_v4.png SHA-256: {sha256_of(v4_png)} (OK)")
    print(f"[REPRO VERIFIED] Fig8_v4.pdf SHA-256: {sha256_of(v4_pdf)} (OK)")
    print(f"[REPRO VERIFIED] Isolated output dir: {out_dir}")
    print(f"[REPRO VERIFIED] Reproduced Fig8_v7.png SHA-256: {repro_png_sha}")
    print(f"[REPRO VERIFIED] Byte-identical to sealed Fig8.png ({EXPECTED_SEALED_FIG8_PNG_SHA}): {repro_png_sha == EXPECTED_SEALED_FIG8_PNG_SHA}")
    print(f"[REPRO VERIFIED] RGBA pixel-identical to sealed Fig8.png: {pixel_exact}")
    print(f"[REPRO VERIFIED] Original ❀58_重绘Fig8_v7.py & Sealed dir untouched: True")


if __name__ == "__main__":
    main()
