"""Checkerboard for calibrate_stereo.py as an A4 landscape PDF (10x7 squares = 9x6 inner corners, 25 mm).

    python scripts/make_board.py --out docs/visef/ban_co_a4.pdf

Print at 100% ("actual size", not "fit to page"), glue it to something flat and stiff, then MEASURE
one square with a ruler: --square-mm needs the measured value, not 25.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def board(square_mm=25., cols=10, rows=7, dpi=300):
    px = lambda mm: round(mm * dpi / 25.4)
    page = Image.new('L', (px(297), px(210)), 255)
    draw, x0, y0 = ImageDraw.Draw(page), (297 - cols * square_mm) / 2, (210 - rows * square_mm) / 2
    if min(x0, y0) < 5:
        raise SystemExit('the board does not fit on A4 with a white margin')
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                draw.rectangle([px(x0 + c * square_mm), px(y0 + r * square_mm),
                                px(x0 + (c + 1) * square_mm) - 1, px(y0 + (r + 1) * square_mm) - 1], fill=0)
    return page


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--square-mm', type=float, default=25.); ap.add_argument('--out', type=Path, default=Path('docs/visef/ban_co_a4.pdf'))
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    board(a.square_mm).save(a.out, resolution=300)
    print(a.out)
