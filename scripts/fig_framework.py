"""Build the manuscript overview from its editable layout and archived figure assets."""
import os
from pathlib import Path

FIGS = str(Path(__file__).resolve().parents[1] / "manuscript" / "figs")
ASSET = os.path.join(FIGS, "assets")
SEQ = "IV1"
K, SCALE, SIDE, TRANSLATE = 8, 3.0, 672, 0.30     # configuration of the VLM tracker (Ssr3_672_s48_t30)
T_VLM = 30                                        # frame shown in Stage 2 (relative to the initialization frame)
T_OUT = (5, 30, 59)                               # frames shown in Stage 3


def build_assets():
    """Recreate the historical figure thumbnails from the original experiment."""
    import json
    import zlib
    import tracker2 as t2
    from analyze import FULL, VLM2
    from common import RESULTS
    from eval_units import get_units
    from figkit import GREEN, RED, thumb

    os.makedirs(ASSET, exist_ok=True)
    u = [x for x in get_units("trackves60") if x["seq"] == SEQ][0]
    f0 = u["init_frame"]
    want = {f0, f0 + T_VLM - 1, f0 + T_VLM} | {f0 + t for t in T_OUT}
    frames = {fi: im for fi, im in u["source"].frames(f0, max(want)) if fi in want}
    im0, b0 = frames[f0], tuple(float(v) for v in u["init_box"])
    H, W = im0.shape[:2]
    meta = {"frame_aspect": W / H}

    # Stage 1: initialization frame and the adaptation views of the tracker
    thumb(os.path.join(ASSET, "f1_init.png"), im0, [(b0, GREEN, False)], W / H, focus=(0, 0, W, H))
    views = t2.make_views_sr(im0, b0, "tbr", K, zlib.crc32(SEQ.encode()), SCALE, SIDE, translate=TRANSLATE)
    assert len(views) == K and views[1][0].shape == im0.shape
    c0, cb0 = views[0]
    meta["crop_aspect"] = c0.shape[1] / c0.shape[0]
    thumb(os.path.join(ASSET, "f1_c0.png"), c0, [(cb0, GREEN, False)], meta["crop_aspect"], focus=(0, 0, c0.shape[1], c0.shape[0]))
    for i in range(4):
        v, vb = views[2 + i]
        thumb(os.path.join(ASSET, f"f1_view{i + 1}.png"), v, [(vb, GREEN, False)], v.shape[1] / v.shape[0], focus=(0, 0, v.shape[1], v.shape[0]))

    # Stage 2: search region of frame T_VLM around the previous box of the VLM tracker, with its detection
    vlm = json.load(open(os.path.join(RESULTS, f"v2_trackves60_fold_{VLM2}_tissue.json")))[SEQ]
    ft = f0 + T_VLM
    assert vlm["modes"][str(ft)] == "crop", vlm["modes"][str(ft)]
    ref = b0 if T_VLM == 1 else tuple(vlm["pred"][str(ft - 1)])
    crop, m = t2.search_crop(frames[ft], ref, SCALE, SIDE)
    det = t2.to_crop_box(tuple(vlm["raw"][str(ft)]), m)
    meta["sr_aspect"] = crop.shape[1] / crop.shape[0]
    thumb(os.path.join(ASSET, "f1_vlm_sr.png"), crop, [(det, RED, False)], meta["sr_aspect"], focus=(0, 0, crop.shape[1], crop.shape[0]))

    # Stage 3: output of the full tracker (red) and ground truth (green, dashed)
    full = json.load(open(os.path.join(RESULTS, f"v2_trackves60_fold_{FULL}_tissue.json")))[SEQ]
    for i, t in enumerate(T_OUT):
        f = f0 + t
        thumb(os.path.join(ASSET, f"f1_out{i + 1}.png"), frames[f], [(u["gt"][f], GREEN, True), (tuple(full["pred"][str(f)]), RED, False)],
              1.5, focus=tuple(full["pred"][str(f)]))
    return meta


def main():
    """Compile the editable figure using its existing manuscript thumbnails."""
    import subprocess
    import tempfile
    from pathlib import Path

    figs = Path(FIGS)
    with tempfile.TemporaryDirectory() as scratch:
        pdf = Path(scratch) / "fig_framework_tikz_r1.pdf"
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode",
                        f"-output-directory={scratch}", "fig_framework_tikz_r1.tex"], cwd=figs, check=True)
        subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", str(pdf),
                        str(figs / "fig_framework_r1")], check=True)
        import shutil
        shutil.copyfile(pdf, figs / "fig_framework_r1.pdf")


if __name__ == "__main__":
    main()
