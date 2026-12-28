"""One stripped, oriented RGB photograph in; one JSON trace out."""
import json
import sys
from PIL import Image
import numpy as np


def classify(rgb):
    # stage: crop gray
    w, h = rgb.size
    side = min(w, h)
    x, y = (w-side)//2, (h-side)//2
    crop = [x, y, x+side, y+side]
    small = rgb.crop(crop).resize((96, 96), Image.Resampling.LANCZOS)
    gray = np.asarray(small.convert("L"), dtype=int)
    # stage: threshold dark
    threshold = int(np.percentile(gray[16:80, 16:80], 15))
    dark = gray <= threshold
    # stage: box rows peak_y width
    box = [36, 36, 60, 72]
    rows = dark[36:72, 36:60].sum(axis=1)
    peak_y = 36 + int(rows.argmax())
    width = int(rows.max())
    # stage: local shade
    from PIL import ImageFilter
    local = np.asarray(small.convert("L").filter(ImageFilter.BoxBlur(12)), dtype=int)
    shade = (gray < 90) & (local - gray >= 18)
    # stage: density patch mass
    windows = np.lib.stride_tricks.sliding_window_view(shade, (7, 9))
    density = windows[33:69, 29:59].sum(axis=(-1, -2))
    r, c = np.unravel_index(density.argmax(), density.shape)
    patch = [29+int(c), 33+int(r), 38+int(c), 40+int(r)]
    mass = int(density.max())
    # stage: center_box center_patch center_mass
    # Restrict patch centers to x=40..55 and y=42..71.
    center_box = [40, 42, 56, 72]
    central = density[6:, 7:23]
    cy, cx = np.unravel_index(central.argmax(), central.shape)
    center_patch = [36+int(cx), 39+int(cy), 45+int(cx), 46+int(cy)]
    center_mass = int(central.max())
    # stage: below_box below_rows support
    # A nose or open mouth is expected to cast a continuing shadow below.
    left, top, right, bottom = center_patch
    below_box = [left, bottom, right, bottom+4]
    below_rows = shade[bottom:bottom+4, left:right].sum(axis=1)
    support = int(below_rows.sum())
    # stage: prediction branch
    if center_mass < 48:
        prediction, branch = "cat", "no_dense_central_shadow"
    elif support < 12:
        prediction, branch = "cat", "shadow_ends_abruptly"
    else:
        prediction, branch = "dog", "sustained_central_shadow"
    return dict(below_box=below_box, below_rows=below_rows.tolist(), support=support,
                center_box=center_box, center_patch=center_patch, center_mass=center_mass,
                local=local.tolist(), shade=shade.astype(int).tolist(),
                density=density.tolist(), patch=patch, mass=mass,
                crop=crop, gray=gray.tolist(), threshold=threshold,
                dark=dark.astype(int).tolist(), box=box, rows=rows.tolist(),
                peak_y=peak_y, width=width, prediction=prediction, branch=branch)


if __name__ == "__main__":
    with Image.open(sys.argv[1]) as image:
        print(json.dumps(classify(image.convert("RGB"))))
