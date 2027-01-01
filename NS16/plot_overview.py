"""Draw the bilingual energy comparison from the same six tables as check_claims.

Optional tooling. In NS16 run python -B plot_overview.py PATH_TO_NEW_DIRECTORY
with matplotlib installed. Supply --ko-font path/to/font.ttf for Korean labels
on a system without Malgun Gothic or Noto Sans CJK KR. Fonts are not copied.
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_claims import summary


def draw(data, ko, folder, ko_font=None):
    def t(en, kr):
        return kr if ko else en

    def font(bold):
        weight = "bold" if bold else "normal"
        if not ko:
            return font_manager.FontProperties(family="DejaVu Sans", weight=weight)
        if ko_font:
            return font_manager.FontProperties(fname=ko_font, weight=weight)
        for family in ["Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"]:
            candidate = font_manager.FontProperties(family=family, weight=weight)
            try:
                font_manager.findfont(candidate, fallback_to_default=False)
                return candidate
            except ValueError:
                pass
        raise RuntimeError("Please supply --ko-font for the Korean chart.")

    normal, bold = font(False), font(True)
    bg, ink, muted, line = "#0B1828", "#F4F8FD", "#BDCDE1", "#344B64"
    colors = {"A": "#51E1C2", "J": "#FFCA73"}
    w, h = 1340, 748
    fig = Figure(figsize=(w / 72, h / 72), dpi=72, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0), facecolor=bg)
    ax.set_axis_off()

    def label(x, y, s, size=24, color=ink, strong=False, align="left"):
        return ax.text(x, y, s, va="center", ha=align, color=color,
                       fontproperties=bold if strong else normal, fontsize=size)

    label(40, 48, t("Removing the local cubic term reverses the ranking",
                    "각 층의 3차항을 빼자 두 모델의 오판 순서가 뒤집혔다"), 38, ink, True)
    n = data["fields_per_method"]
    label(41, 101, t(f"Energy fell on all {n:,} reference fields. The chart counts predictions of an increase.",
                     f"같은 유동장 {n:,}개에서 기준 해의 에너지는 모두 감소했다. 그래프는 증가를 예측한 건수다."), 23, muted)
    ax.plot([40, w-40], [141, 141], color=line, lw=1.5)
    x0, x1 = 335, 995
    label(x0, 184, t("Original networks", "원본 신경망"), 27, ink, True, "center")
    label(x1, 184, t("Local cubic removed in all four layers", "네 층 모두에서 국소 3차항만 제거"),
          24, ink, True, "center")
    def y(count):
        return 595 - 82 * (math.log10(count)-1)
    for count in (10, 100, 1_000, 10_000, 100_000):
        yy = y(count)
        ax.plot([x0, x1], [yy, yy], color=line, lw=1.3, ls=(0,(3,5)))
        label(110, yy, f"{count:,}", 19, muted, align="right")
    for x in (x0, x1):
        ax.plot([x, x], [y(100_000)-10, y(10)+10], color="#506980", lw=2)
    for fit, marker in [("A", "o"), ("J", "s")]:
        v = data[fit]
        a, b = v["original_energy"], v["remove_local_cubic_energy"]
        c = colors[fit]
        ax.plot([x0, x1], [y(a), y(b)], color=c, lw=6, marker=marker, markersize=22,
                markeredgewidth=3.5, markeredgecolor=bg, solid_capstyle="round")
        for x, value, align in [(x0-26, a, "right"), (x1+26, b, "left")]:
            label(x, y(value), f"{fit}  {value:,}", 32, c, True, align)
    ax.plot([40, w-40], [639, 639], color=line, lw=1.5)
    label(40, 675, t("A   Alternating", "A   교대학습"), 22, colors["A"], True)
    label(303, 675, t("J   Conditioned joint", "J   입력을 변환한 공동학습"), 22, colors["J"], True)
    label(w-40, 675, t("Log scale  ·  Each grid step is 10×", "세로축은 로그 눈금  ·  한 칸마다 10배"),
          21, muted, align="right")
    label(40, 717, t("Same three trained pairs before and after the intervention. Both methods made more errors.",
                     "세 학습 쌍에 같은 입력을 사용했다. 두 방법 모두 개입 후 오판이 늘었다."), 21, muted)
    dest = folder / t("energy-en.png", "energy-ko.png")
    fig.savefig(dest, dpi=96, facecolor=bg, metadata={"Title": "NS16 energy-gain counts"})
    print(dest.name, matplotlib.__version__)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--ko-font", type=Path)
    args = ap.parse_args()
    checked = summary()
    args.output.mkdir(parents=True, exist_ok=False)
    for korean in (False, True):
        draw(checked, korean, args.output, args.ko_font)
