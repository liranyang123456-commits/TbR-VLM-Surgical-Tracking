"""Small layout kit for the two schematic figures (Fig. 1 and Fig. 2).

Every box, thumbnail, text item and arrow is placed with explicit coordinates (cm), so that the layout
can be checked by program instead of by eye:
  * check_geometry(): arrows are horizontal or vertical, start and end on the edge of their boxes, cross no
    other box, thumbnail or arrow; boxes do not overlap and lie inside a panel; thumbnails lie inside a box.
  * check_text(pdf): after compilation, the word boxes reported by `pdftotext -bbox` must lie inside their
    box (or in a declared free zone), must not touch a thumbnail and must not overlap each other.
A figure is only written when both checks pass."""
import math
import os
import re
import subprocess

import cv2

CM = 72.0 / 2.54            # PDF points per cm
BORDER = 2.0 * 72.0 / 72.27  # standalone border of 2pt (TeX points) in PDF points
EPS = 1e-6

PREAMBLE = r"""\documentclass[border=2pt,tikz]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{xcolor}
\usetikzlibrary{arrows.meta}
\definecolor{cA}{RGB}{204,122,10}
\definecolor{cB}{RGB}{46,100,172}
\definecolor{cC}{RGB}{16,134,96}
\definecolor{cRed}{RGB}{200,36,36}
\definecolor{cGrn}{RGB}{22,146,40}
\definecolor{cTxt}{RGB}{20,26,34}
\definecolor{cSub}{RGB}{70,80,94}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm]
"""


def _inter(a, b, pad=0.0):
    """Do the rectangles (x0, y0, x1, y1) intersect with positive area (after padding a)?"""
    return a[0] - pad < b[2] - EPS and b[0] < a[2] + pad - EPS and a[1] - pad < b[3] - EPS and b[1] < a[3] + pad - EPS


def _inside(a, b, margin=0.0):
    return a[0] >= b[0] + margin - EPS and a[1] >= b[1] + margin - EPS and a[2] <= b[2] - margin + EPS and a[3] <= b[3] - margin + EPS


class Fig:
    def __init__(self, x0, y0, x1, y1):
        self.bb = (x0, y0, x1, y1)
        self.tex = [PREAMBLE, f"\\useasboundingbox ({x0:.3f},{y0:.3f}) rectangle ({x1:.3f},{y1:.3f});\n"]
        self.panels, self.boxes, self.images, self.arrows, self.free = [], {}, [], [], []

    # ------------------------------------------------------------------ drawing
    def panel(self, x0, y0, x1, y1, color):
        self.panels.append((x0, y0, x1, y1))
        self.tex.append(f"\\filldraw[rounded corners=4pt, fill={color}!5, draw={color}!70, line width=0.7pt] "
                        f"({x0:.3f},{y0:.3f}) rectangle ({x1:.3f},{y1:.3f});\n")

    def box(self, name, x0, y0, x1, y1, color, core=False):
        self.boxes[name] = (x0, y0, x1, y1)
        fill, lw = (f"{color}!14", 0.9) if core else ("white", 0.6)
        self.tex.append(f"\\filldraw[rounded corners=2.5pt, fill={fill}, draw={color}!85!black, line width={lw}pt] "
                        f"({x0:.3f},{y0:.3f}) rectangle ({x1:.3f},{y1:.3f});\n")

    def free_zone(self, x0, y0, x1, y1):
        """Region outside the boxes in which text is allowed (stage headers)."""
        self.free.append((x0, y0, x1, y1))

    def text(self, x, y, s, size="scriptsize", bold=False, color="cTxt"):
        font = f"\\{size}" + ("\\bfseries" if bold else "")
        self.tex.append(f"\\node[inner sep=0pt, font={font}, text={color}] at ({x:.3f},{y:.3f}) {{{s}}};\n")

    def image(self, cx, cy, w, h, path, color):
        r = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        self.images.append(r)
        self.tex.append(f"\\node[inner sep=0pt] at ({cx:.3f},{cy:.3f}) {{\\includegraphics[width={w:.3f}cm,height={h:.3f}cm]{{{path}}}}};\n")
        self.tex.append(f"\\draw[{color}!80!black, line width=0.5pt] ({r[0]:.3f},{r[1]:.3f}) rectangle ({r[2]:.3f},{r[3]:.3f});\n")
        return r

    def obstacle(self, x0, y0, x1, y1):
        """A drawn element (plot, schematic) that text and arrows must avoid, like a thumbnail."""
        self.images.append((x0, y0, x1, y1))

    def raw(self, s):
        self.tex.append(s + "\n")

    def arrow(self, p, q, src, dst, color="cTxt", dashed=False):
        self.arrows.append((p, q, src, dst))
        style = "densely dashed, " if dashed else ""
        self.tex.append(f"\\draw[{style}-{{Stealth[length=5pt,width=4pt]}}, line width=0.8pt, draw={color}] "
                        f"({p[0]:.3f},{p[1]:.3f}) -- ({q[0]:.3f},{q[1]:.3f});\n")

    # ------------------------------------------------------------------ checks
    def check_geometry(self):
        err = []
        names = list(self.boxes)
        for i, a in enumerate(names):
            if not any(_inside(self.boxes[a], p, 0.1) for p in self.panels):
                err.append(f"box {a} is not inside a panel (0.1 cm margin)")
            for b in names[i + 1:]:
                if _inter(self.boxes[a], self.boxes[b], pad=0.1):
                    err.append(f"boxes {a} and {b} overlap or are closer than 0.1 cm")
        for k, r in enumerate(self.images):
            if not any(_inside(r, b, 0.05) for b in self.boxes.values()):
                err.append(f"thumbnail {k} is not inside a box (0.05 cm margin)")
            for r2 in self.images[k + 1:]:
                if _inter(r, r2, pad=0.05):
                    err.append(f"thumbnails overlap near ({r[0]:.2f},{r[1]:.2f})")
        segs = []
        for (p, q, src, dst) in self.arrows:
            if abs(p[0] - q[0]) > EPS and abs(p[1] - q[1]) > EPS:
                err.append(f"arrow {src}->{dst} is neither horizontal nor vertical")
                continue
            if math.hypot(p[0] - q[0], p[1] - q[1]) < 0.35:
                err.append(f"arrow {src}->{dst} is shorter than 0.35 cm")
            for end, name in ((p, src), (q, dst)):
                b = self.boxes[name]
                on_edge = (abs(end[0] - b[0]) < 1e-3 or abs(end[0] - b[2]) < 1e-3) and b[1] + 0.1 <= end[1] <= b[3] - 0.1 or \
                          (abs(end[1] - b[1]) < 1e-3 or abs(end[1] - b[3]) < 1e-3) and b[0] + 0.1 <= end[0] <= b[2] - 0.1
                if not on_edge:
                    err.append(f"arrow {src}->{dst}: end {end} is not on an edge of box {name}")
            seg = (min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))
            thin = (seg[0] - 0.06, seg[1] - 0.06, seg[2] + 0.06, seg[3] + 0.06)     # arrow with its head width
            # the part of the arrow strictly between its two boxes
            inner = (seg[0] + (0.01 if seg[2] > seg[0] else -0.06), seg[1] + (0.01 if seg[3] > seg[1] else -0.06),
                     seg[2] - (0.01 if seg[2] > seg[0] else -0.06), seg[3] - (0.01 if seg[3] > seg[1] else -0.06))
            for name, b in self.boxes.items():
                if _inter(inner if name in (src, dst) else thin, b):
                    err.append(f"arrow {src}->{dst} runs through box {name}")
            for r in self.images:
                if _inter(thin, r):
                    err.append(f"arrow {src}->{dst} runs over a thumbnail")
            for (s2, n2) in segs:
                if _inter(thin, s2, pad=0.06):
                    err.append(f"arrow {src}->{dst} crosses or touches arrow {n2}")
            segs.append((seg, f"{src}->{dst}"))
        return err

    def words(self, pdf):
        out = subprocess.run(["pdftotext", "-bbox", pdf, "-"], capture_output=True).stdout.decode("utf-8", errors="ignore")
        ws = []
        for m in re.finditer(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>', out):
            x0, y0, x1, y1 = (float(v) for v in m.groups()[:4])
            X0, Y0, X1, Y1 = self.bb
            ws.append(((X0 + (x0 - BORDER) / CM, Y1 - (y1 - BORDER) / CM, X0 + (x1 - BORDER) / CM, Y1 - (y0 - BORDER) / CM), m.group(5)))
        return ws

    def check_text(self, pdf):
        err, ws = [], self.words(pdf)
        for (r, w) in ws:
            # glyph boxes of pdftotext include the full ascent and descent; use the middle 60% of the height
            h = r[3] - r[1]
            core = (r[0], r[1] + 0.2 * h, r[2], r[3] - 0.2 * h)
            cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            home = [b for b in list(self.boxes.values()) + self.free if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
            if not home:
                err.append(f"text '{w}' at ({cx:.2f},{cy:.2f}) is outside every box")
            elif not _inside(core, home[0], 0.06):
                err.append(f"text '{w}' at ({cx:.2f},{cy:.2f}) touches or leaves the border of its box")
            for k in self.images:
                if _inter(core, k, pad=0.03):
                    err.append(f"text '{w}' at ({cx:.2f},{cy:.2f}) touches a thumbnail")
        for i, (a, wa) in enumerate(ws):
            ha = a[3] - a[1]
            ca = (a[0], a[1] + 0.2 * ha, a[2], a[3] - 0.2 * ha)
            for (b, wb) in ws[i + 1:]:
                hb = b[3] - b[1]
                cb = (b[0], b[1] + 0.2 * hb, b[2], b[3] - 0.2 * hb)
                ox, oy = min(ca[2], cb[2]) - max(ca[0], cb[0]), min(ca[3], cb[3]) - max(ca[1], cb[1])
                # a subscript is kerned under its italic base letter by a few hundredths of a cm (font metrics,
                # not a collision); anything beyond 0.03 cm is reported
                if ox > 0.03 and oy > 0.0:
                    err.append(f"texts '{wa}' and '{wb}' overlap by {ox:.3f} cm near ({a[0]:.2f},{a[1]:.2f})")
        return err, len(ws)

    # ------------------------------------------------------------------ output
    def build(self, figs_dir, stem, out_name):
        err = self.check_geometry()
        if err:
            raise SystemExit("layout check failed:\n  " + "\n  ".join(err))
        tex = os.path.join(figs_dir, stem + ".tex")
        with open(tex, "w", encoding="utf-8") as fh:
            fh.write("".join(self.tex) + "\\end{tikzpicture}\n\\end{document}\n")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", stem + ".tex"], cwd=figs_dir, check=True, stdout=subprocess.DEVNULL)
        pdf = os.path.join(figs_dir, stem + ".pdf")
        err, n = self.check_text(pdf)
        if err:
            raise SystemExit("text check failed:\n  " + "\n  ".join(err))
        out = os.path.join(figs_dir, out_name + ".pdf")
        os.replace(pdf, out)
        subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", out, os.path.join(figs_dir, out_name)], check=True)
        w, h = self.bb[2] - self.bb[0], self.bb[3] - self.bb[1]
        print(f"{out_name}.pdf: {w:.1f} x {h:.1f} cm; {len(self.boxes)} boxes, {len(self.images)} thumbnails, {len(self.arrows)} arrows, "
              f"{n} words; geometry and text checks passed")
        return out


# ---------------------------------------------------------------------- thumbnails
def thumb(path, im, boxes, aspect, focus=None, width=520):
    """Save `im` cropped to the aspect ratio (width / height) around `focus` (default: the first box), with the
    boxes drawn on it. boxes: list of (box, bgr colour, dashed). The image is cropped, never stretched."""
    H, W = im.shape[:2]
    fx, fy, fw, fh = focus or boxes[0][0]
    cw, ch = (W, int(round(W / aspect))) if W / H <= aspect else (int(round(H * aspect)), H)
    cw, ch = min(cw, W), min(ch, H)
    x0 = int(round(min(max(0.0, fx + fw / 2 - cw / 2), W - cw)))
    y0 = int(round(min(max(0.0, fy + fh / 2 - ch / 2), H - ch)))
    out = im[y0:y0 + ch, x0:x0 + cw].copy()
    s = width / float(cw)
    out = cv2.resize(out, (width, int(round(ch * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    for b, col, dashed in boxes:
        if b is None:
            continue
        p0 = (int(round((b[0] - x0) * s)), int(round((b[1] - y0) * s)))
        p1 = (int(round((b[0] + b[2] - x0) * s)), int(round((b[1] + b[3] - y0) * s)))
        p0 = (max(3, p0[0]), max(3, p0[1])); p1 = (min(out.shape[1] - 4, p1[0]), min(out.shape[0] - 4, p1[1]))
        if not dashed:
            cv2.rectangle(out, p0, p1, (15, 15, 15), 7, lineType=cv2.LINE_AA)   # dark halo: visible on any background
            cv2.rectangle(out, p0, p1, col, 4, lineType=cv2.LINE_AA)
        else:
            for a, b2 in ((p0, (p1[0], p0[1])), ((p1[0], p0[1]), p1), (p1, (p0[0], p1[1])), ((p0[0], p1[1]), p0)):
                n = max(1, int(math.hypot(b2[0] - a[0], b2[1] - a[1])))
                for d0 in range(0, n, 24):
                    d1 = min(n, d0 + 12)
                    q0 = (int(a[0] + (b2[0] - a[0]) * d0 / n), int(a[1] + (b2[1] - a[1]) * d0 / n))
                    q1 = (int(a[0] + (b2[0] - a[0]) * d1 / n), int(a[1] + (b2[1] - a[1]) * d1 / n))
                    cv2.line(out, q0, q1, (15, 15, 15), 7, lineType=cv2.LINE_AA)
                    cv2.line(out, q0, q1, col, 4, lineType=cv2.LINE_AA)
    cv2.imwrite(path, out)


GREEN, RED = (40, 235, 50), (45, 50, 245)
