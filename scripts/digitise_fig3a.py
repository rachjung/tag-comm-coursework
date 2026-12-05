"""Read a curve off Fig. 3(a) of the TAG paper (arXiv:2502.15425, page 7).

The paper gives no table of numbers, so this recovers an APPROXIMATE curve from the figure:
render page 7 at 500 dpi, crop Fig. 3(a), pick out the curve by its legend colour, and convert
pixel positions to (episode, reward) using the figure's gridlines.
Curves: 3ppo (pink) and 3ppo-comm (grey). The grey line is partly hidden under other curves
before episode ~5000, so early values for 3ppo-comm are less reliable.
Usage: python scripts/digitise_fig3a.py path/to/TAG.pdf 3ppo results/paper_fig3a_3ppo.csv
       python scripts/digitise_fig3a.py path/to/TAG.pdf 3ppo-comm results/paper_fig3a_3ppo-comm.csv
Requires poppler's `pdftoppm` (conda install -c conda-forge poppler).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Calibration measured on the crop (pixels): y of reward -6 and -8 gridlines, x of episode 2500 and 20000 gridlines
Y_M6, Y_M8 = 483.0, 614.5
X_2500, X_20000 = 373.0, 1497.0
CROP = (0.08, 0.07, 0.52, 0.24)  # fractions of the page: left, top, right, bottom
CURVES = {  # legend colour (RGB) and colour tolerance
    "3ppo": (np.array([247, 129, 191]), 45),
    "3ppo-comm": (np.array([153, 153, 153]), 30),
}


def main(pdf, curve, out_csv):
    colour, tol = CURVES[curve]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-f", "7", "-l", "7", "-r", "500", "-png", pdf, f"{tmp}/p"], check=True)
        page = Image.open(next(Path(tmp).glob("p-*.png"))).convert("RGB")
    W, H = page.size
    a = np.array(page.crop((int(W * CROP[0]), int(H * CROP[1]), int(W * CROP[2]), int(H * CROP[3])))).astype(int)
    ppy = (Y_M8 - Y_M6) / 2.0          # pixels per reward unit
    ppx = (X_20000 - X_2500) / 17500   # pixels per episode
    x0 = X_2500 - 2500 * ppx           # x pixel of episode 0
    mask = np.abs(a - colour).sum(axis=2) < tol
    mask[:150] = False; mask[700:] = False; mask[:, :int(x0)] = False; mask[:, int(X_20000) + 3:] = False
    rows = []
    for x in range(int(x0) + 1, int(X_20000) + 3):
        ys = np.nonzero(mask[:, x])[0]
        if len(ys):
            rows.append(((x - x0) / ppx, -6 + (Y_M6 - np.median(ys)) / ppy))
    df = pd.DataFrame(rows, columns=["episode", "reward"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} points to {out_csv}")
    for ep in [500, 1000, 2000, 5000, 10000, 15000, 19900]:
        s = df[(df.episode - ep).abs() <= 250]
        print(f"  episode ~{ep:6d}: {s.reward.median():6.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])