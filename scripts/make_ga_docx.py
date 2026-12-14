"""Graphical_Abstract_Caption.docx from the compiled caption (numbers resolved by LaTeX)."""
import os
import re
import subprocess

from docx import Document
from docx.shared import Pt

from common import ROOT

COVER = os.path.join(ROOT, "cover")
txt = subprocess.run(["pdftotext", os.path.join(COVER, "Graphical_Abstract_Caption.pdf"), "-"],
                     capture_output=True, text=True, encoding="utf-8").stdout
cap = txt[txt.index("Caption.") + len("Caption."):]
cap = re.sub(r"-\n", "-", cap)
cap = re.sub(r"\s+", " ", cap).strip()
cap = re.sub(r"\s\d+$", "", cap)  # page number
doc = Document()
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(11)
doc.add_heading("Graphical Abstract Caption", level=1)
doc.add_paragraph(cap)
out = os.path.join(COVER, "Graphical_Abstract_Caption.docx")
doc.save(out)
print(out, len(cap.split()), "words")
print(cap)
