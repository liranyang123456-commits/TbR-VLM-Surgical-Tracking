"""Fig. 2 (manuscript/figs/fig_tbr_views_r1.pdf, .png): Track-by-Rendering on TrackVes EV1.
Redesigned in clean Nature BME / IEEE TMI white-canvas vector style (zero colored UI cards):
  (a) Real visual & geometric decomposition on EV1 showing C_0 with inscribed ellipse E(b_0),
      chirality-preserving affine-warped patch comparing tight ellipse-mapped box b'_k (Eq. 4, solid green)
      against loose corner-mapped box (dashed crimson), plus analytical geometry schematic.
  (b) Exact K = 8 synthesized initialization views (C_0, I_0, C'_1..C'_6) discarded at t = 0+.
"""
import math
import os
import subprocess
import zlib

import cv2
import numpy as np

from common import ROOT
from eval_units import get_units
from figkit import GREEN, RED, thumb
import tracker2 as t2

FIGS = os.path.join(ROOT, "manuscript", "figs")
ASSET = os.path.join(FIGS, "assets")
os.makedirs(ASSET, exist_ok=True)

SEQ = "EV1"
K, SCALE, SIDE, TRANSLATE = 8, 3.0, 672, 0.30


def make_demo_patches(im0, b0):
    """Create real visual patches for Panel (a):
    1) f2_demo_orig.png: crop around b0 showing b0 (green) and inscribed ellipse E(b0).
    2) f2_demo_warp.png: 26-deg rotated + sheared crop showing tight ellipse box (green solid)
       vs loose 4-corner bounding box (red dashed).
    """
    x, y, w, h = [float(v) for v in b0]
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(2.6 * max(w, h), 180.0)
    H, W = im0.shape[:2]
    x0 = int(round(max(0, min(W - side, cx - side / 2))))
    y0 = int(round(max(0, min(H - side, cy - side / 2))))
    s_int = int(round(min(side, W - x0, H - y0)))
    crop = im0[y0:y0 + s_int, x0:x0 + s_int].copy()
    scale_vis = 360.0 / s_int
    vis0 = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_CUBIC)

    bx, by, bw, bh = (x - x0) * scale_vis, (y - y0) * scale_vis, w * scale_vis, h * scale_vis
    ecx, ecy = int(round(bx + bw / 2)), int(round(by + bh / 2))
    p0, p1 = (int(round(bx)), int(round(by))), (int(round(bx + bw)), int(round(by + bh)))
    cv2.rectangle(vis0, p0, p1, (15, 15, 15), 5, lineType=cv2.LINE_AA)
    cv2.rectangle(vis0, p0, p1, GREEN, 3, lineType=cv2.LINE_AA)
    cv2.ellipse(vis0, (ecx, ecy), (int(round(bw / 2)), int(round(bh / 2))), 0, 0, 360, (255, 240, 120), 2, lineType=cv2.LINE_AA)
    cv2.imwrite(os.path.join(ASSET, "f2_demo_orig.png"), vis0)

    # Apply a clean 26-deg rotation + mild shear + endoscopic gain
    th = math.radians(26.0)
    c, s = math.cos(th), math.sin(th)
    gx, gy = 0.10, -0.06
    M2 = np.array([[c, -s], [s, c]], dtype=np.float64) @ np.array([[1.0, gx], [gy, 1.0]], dtype=np.float64)
    A = np.zeros((2, 3), dtype=np.float64)
    A[:, :2] = M2
    center = np.array([bx + bw / 2.0, by + bh / 2.0])
    A[:, 2] = center - M2 @ center
    vis_raw = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_CUBIC)
    warped = cv2.warpAffine(vis_raw, A, (360, 360), borderMode=cv2.BORDER_REFLECT_101)
    warped = np.clip(1.12 * warped.astype(np.float32) + np.array([-6.0, 4.0, 10.0], dtype=np.float32), 0, 255).astype(np.uint8)

    # Tight ellipse-mapped half-extents (Eq. 4) vs loose 4-corner half-extents
    a_h, b_h = bw / 2.0, bh / 2.0
    ew = math.hypot(M2[0, 0] * a_h, M2[0, 1] * b_h)
    eh = math.hypot(M2[1, 0] * a_h, M2[1, 1] * b_h)
    corners = np.array([[-a_h, -b_h], [a_h, -b_h], [a_h, b_h], [-a_h, b_h]]) @ M2.T
    kw, kh = float(np.max(np.abs(corners[:, 0]))), float(np.max(np.abs(corners[:, 1])))

    # Draw dashed red corner box
    kp0 = (int(round(center[0] - kw)), int(round(center[1] - kh)))
    kp1 = (int(round(center[0] + kw)), int(round(center[1] + kh)))
    for q_a, q_b in ((kp0, (kp1[0], kp0[1])), ((kp1[0], kp0[1]), kp1), (kp1, (kp0[0], kp1[1])), ((kp0[0], kp1[1]), kp0)):
        dist = max(1, int(math.hypot(q_b[0] - q_a[0], q_b[1] - q_a[1])))
        for d0 in range(0, dist, 18):
            d1 = min(dist, d0 + 10)
            u0 = (int(q_a[0] + (q_b[0] - q_a[0]) * d0 / dist), int(q_a[1] + (q_b[1] - q_a[1]) * d0 / dist))
            u1 = (int(q_a[0] + (q_b[0] - q_a[0]) * d1 / dist), int(q_a[1] + (q_b[1] - q_a[1]) * d1 / dist))
            cv2.line(warped, u0, u1, (15, 15, 15), 5, lineType=cv2.LINE_AA)
            cv2.line(warped, u0, u1, RED, 3, lineType=cv2.LINE_AA)

    # Draw solid green ellipse-mapped box
    ep0 = (int(round(center[0] - ew)), int(round(center[1] - eh)))
    ep1 = (int(round(center[0] + ew)), int(round(center[1] + eh)))
    cv2.rectangle(warped, ep0, ep1, (15, 15, 15), 5, lineType=cv2.LINE_AA)
    cv2.rectangle(warped, ep0, ep1, GREEN, 3, lineType=cv2.LINE_AA)
    cv2.imwrite(os.path.join(ASSET, "f2_demo_warp.png"), warped)


def build_assets():
    u = [x for x in get_units("trackves20") if x["seq"] == SEQ][0]
    im0 = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
    make_demo_patches(im0, u["init_box"])
    views = t2.make_views_sr(im0, u["init_box"], "tbr", K, zlib.crc32(SEQ.encode()), SCALE, SIDE, translate=TRANSLATE)
    assert len(views) == K and views[1][0].shape == im0.shape
    aspects = []
    for k, (v, b) in enumerate(views):
        a = v.shape[1] / v.shape[0]
        thumb(os.path.join(ASSET, f"f2_view{k}.png"), v, [(b, GREEN, False)], a, focus=(0, 0, v.shape[1], v.shape[0]), width=480)
        aspects.append(a)
    return aspects


def main():
    aspects = build_assets()
    tex = r"""\documentclass[border=3pt,tikz]{standalone}
\usepackage[T1]{fontenc}
\usepackage[scaled=0.94]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{xcolor}
\usetikzlibrary{arrows.meta}

\definecolor{cInk}{RGB}{22,29,39}
\definecolor{cSub}{RGB}{88,99,116}
\definecolor{cHair}{RGB}{206,214,224}
\definecolor{cForest}{RGB}{28,124,62}
\definecolor{cCrimson}{RGB}{186,38,44}
\definecolor{cNavy}{RGB}{26,75,132}

\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm]
\useasboundingbox (0.00,0.00) rectangle (8.90,4.85);

% Top clean Nature-style headers
\node[anchor=west, font=\fontsize{8.0}{9.0}\selectfont\bfseries, text=cInk] at (0.00,4.66) {a};
\node[anchor=west, font=\fontsize{6.8}{7.8}\selectfont\bfseries, text=cInk] at (0.28,4.66) {Ellipse-mapped rendering};
\draw[cInk!75, line width=0.5pt] (0.00,4.45) -- (3.05,4.45);

\node[anchor=west, font=\fontsize{8.0}{9.0}\selectfont\bfseries, text=cInk] at (3.30,4.66) {b};
\node[anchor=west, font=\fontsize{6.8}{7.8}\selectfont\bfseries, text=cInk] at (3.58,4.66) {One-shot view set ($K{=}8$, discarded at $t{=}0^+$)};
\draw[cInk!75, line width=0.5pt] (3.30,4.45) -- (8.88,4.45);

\draw[cHair, line width=0.45pt] (3.17,0.12) -- (3.17,4.45);

% Panel (a): Real patch -> Warped patch + Analytical ellipse geometry
\node[inner sep=0pt] at (0.72,3.58) {\includegraphics[width=1.32cm,height=1.32cm]{assets/f2_demo_orig.png}};
\draw[cInk!60, line width=0.45pt] (0.06,2.92) rectangle (1.38,4.24);
\node[font=\fontsize{5.4}{6.2}\selectfont, text=cSub] at (0.72,2.72) {$b_0$ \& $\mathcal{E}(b_0)$};

\draw[-{Stealth[length=3.2pt,width=2.5pt]}, cInk, line width=0.6pt] (1.41,3.58) -- (1.67,3.58);

\node[inner sep=0pt] at (2.36,3.58) {\includegraphics[width=1.32cm,height=1.32cm]{assets/f2_demo_warp.png}};
\draw[cInk!60, line width=0.45pt] (1.70,2.92) rectangle (3.02,4.24);
\node[font=\fontsize{5.4}{6.2}\selectfont, text=cSub] at (2.36,2.72) {warped $T_k(C_0)$};

% Analytical geometric schematic box below
\draw[cInk!45, line width=0.45pt, rounded corners=1.2pt] (0.06,0.18) rectangle (3.02,2.46);
\node[font=\fontsize{5.8}{6.6}\selectfont\bfseries, text=cInk] at (1.54,2.25) {Analytical extent (Eq.~4)};
\begin{scope}[shift={(1.54,1.38)}, scale=0.72]
  \draw[cCrimson, densely dashed, line width=0.65pt] (-1.04,-0.73) rectangle (1.04,0.73);
  \draw[cForest, line width=0.85pt] (-0.86,-0.57) rectangle (0.86,0.57);
  \begin{scope}[rotate=26]
    \draw[gray!80, line width=0.45pt] (-0.86,-0.38) rectangle (0.86,0.38);
    \filldraw[fill=cForest!14, draw=cForest!85!black, line width=0.55pt] (0,0) ellipse [x radius=0.86, y radius=0.38];
  \end{scope}
\end{scope}
\node[font=\fontsize{4.65}{5.45}\selectfont, text=cInk, align=center] at (1.54,0.48) {\textcolor{cForest}{\textbf{solid:}} ellipse box $b'_k$ \; \textcolor{cCrimson}{\textbf{dashed:}} corners\\[-0.5pt]\textcolor{cSub}{chirality-preserving $\mathrm{SO}(2)$ + photometric}};
"""
    # Panel (b): 2 x 4 grid of the 8 adaptation views
    slot, gap = 1.28, 0.14
    xs0 = 3.34
    labels = ["$C_0$ (crop)", "$I_0$ (frame)"] + [f"$C'_{i}$" for i in range(1, K - 1)]
    body_b = []
    for k in range(K):
        xc = xs0 + slot / 2 + (k % 4) * (slot + gap)
        yc = 3.48 if k < 4 else 1.42
        asp = aspects[k]
        w, h = (slot, slot / asp) if asp >= 1 else (slot * asp, slot)
        x0, y0, x1, y1 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
        body_b.append(f"\\node[inner sep=0pt] at ({xc:.3f},{yc:.3f}) {{\\includegraphics[width={w:.3f}cm,height={h:.3f}cm]{{assets/f2_view{k}.png}}}};")
        body_b.append(f"\\draw[cInk!60, line width=0.45pt] ({x0:.3f},{y0:.3f}) rectangle ({x1:.3f},{y1:.3f});")
        body_b.append(f"\\node[font=\\fontsize{{5.6}}{{6.4}}\\selectfont, text=cInk] at ({xc:.3f},{yc - 0.80:.3f}) {{{labels[k]}}};")

    full_tex = tex + "\n".join(body_b) + "\n\\end{tikzpicture}\n\\end{document}\n"
    tex_path = os.path.join(FIGS, "fig_tbr_tikz_r1.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(full_tex)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "fig_tbr_tikz_r1.tex"], cwd=FIGS, check=True, stdout=subprocess.DEVNULL)
    out_pdf = os.path.join(FIGS, "fig_tbr_views_r1.pdf")
    os.replace(os.path.join(FIGS, "fig_tbr_tikz_r1.pdf"), out_pdf)
    import fitz
    doc = fitz.open(out_pdf)
    doc[0].get_pixmap(dpi=240).save(os.path.join(FIGS, "fig_tbr_views_r1.png"))
    doc.close()
    print("Saved:", out_pdf)


if __name__ == "__main__":
    main()
