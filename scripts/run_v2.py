"""Revision v2 experiments (search-region VLM tracker and SAM 2.1 hybrid).
Usage: python run_v2.py <unit_set> <tissue_rule> <config> <domain>
  unit_set: trackves60 | endovis | surgt | chess | surgt_dev | endovis_dev
  tissue_rule: fold | tissue_ALL ; domain: tissue | instrument | auto (S1 selection file)
  config name, tokens joined by '_':
    [S]sr<scale>_<side> | [S]full      leading S: adapters trained with search-region sampling (*_sr)
    tbr (default) | notta | conv | noaug | geo | photo | fresh | zeroshot   adaptation / adapter
    s<steps>  (default 24)   t<translate %>  (default 15)
    hyb<A|B><check_every> as first token: SAM 2.1 hybrid with VLM re-anchoring (e.g. ShybA0_sr4_448)
    sam2only: SAM 2.1 alone through the same code path
    L | B | S: SAM 2.1 Hiera large / base-plus / small engine (default tiny);  m<px>: minimum search-window side
Development sets use the development instrument adapter (instrument_EV16[_sr])."""
import json
import os
import re
import sys
import zlib

import numpy as np
import torch

import tracker2 as t2
import vlmtrack as vt
from common import RESULTS
from eval_units import get_units
from run_vlm import K, LR, STEPS, PROMPT_VARIANTS
from select_adapter import adapter_dir, tissue_adapter_for

MODE_OF = {"tbr": "tbr", "conv": "conventional", "convnf": "conventional_noflip", "noaug": "none",
           "geo": "tbr_geo", "photo": "tbr_photo"}


def parse_config(name):
    cfg = dict(scale=None, side=None, adapt="tbr", adapter="domain", steps=STEPS, translate=0.15,
               hybrid=False, lost_rule="A", check_every=0, confirm=False, engine="sam2", reprompt_after=0,
               wscale=None, grow=False, vlm_first=False, reinit_mode="reset", fixed_size="off", patch="off",
               full_restart=False, sam2only=False, sr_adapters=False, sam2_size="t", min_win=0, inst_cv=False,
               engine_src=None, arbiter=None)
    toks = name.split("_")
    t = toks.pop(0)
    if t == "sam2only":   # SAM 2.1 alone (optionally with a search window, e.g. sam2only_w4_g_fsa)
        cfg["sam2only"] = True
        for t in toks:
            if re.fullmatch(r"w\d+(\.\d+)?", t):
                cfg["wscale"] = float(t[1:])
            elif t == "g":
                cfg["grow"] = True
            elif t == "fs":
                cfg["fixed_size"] = "on"
            elif t == "fsa":
                cfg["fixed_size"] = "auto"
            elif t == "c":   # SAM 2.1 + CSRT fallback, no VLM
                cfg["engine"] = "fused"
            elif t == "pa":
                cfg["patch"] = "auto"
            elif t == "pk":
                cfg["patch"] = "given"
            elif t == "p":
                cfg["patch"] = "on"
            elif t == "fr":
                cfg["full_restart"] = True
            elif t in ("L", "B", "S"):          # SAM 2.1 Hiera size (default tiny)
                cfg["sam2_size"] = t.lower()
            elif re.fullmatch(r"m\d+", t):      # minimum window side in pixels
                cfg["min_win"] = int(t[1:])
            elif t == "cv":
                cfg["inst_cv"] = True
            elif t in ("Esamurai", "Edam4sam"):   # cycle 4: object engine run by run_engine_conf.py
                cfg["engine_src"] = t[1:]
            elif t == "Eduos":                    # cycle 5: DAM4SAM + SAMURAI, the higher object score decides
                cfg.update(engine_src="dam4sam", arbiter="score")
            else:
                raise ValueError(f"{name}: unknown token {t}")
        return cfg
    if t.startswith("S"):
        cfg["sr_adapters"] = True
        t = t[1:]
    m = re.fullmatch(r"hyb?([AB])(\d+)(c?)([ft]?)", t)
    if m:
        cfg.update(hybrid=True, lost_rule=m.group(1), check_every=int(m.group(2)), confirm=m.group(3) == "c",
                   engine={"f": "fused", "t": "csrt"}.get(m.group(4), "sam2"))
        t = toks.pop(0)
    if t.startswith("sr"):
        cfg["scale"] = float(t[2:])
        cfg["side"] = int(toks.pop(0))
    elif t != "full":
        raise ValueError(name)
    for t in toks:
        if t in MODE_OF:
            cfg["adapt"] = t
        elif t == "notta":
            cfg["adapt"] = "none"
        elif t == "fresh":
            cfg["adapter"] = "fresh"
        elif t == "zeroshot":
            cfg.update(adapter="zeroshot", adapt="none")
        elif re.fullmatch(r"s\d+", t):
            cfg["steps"] = int(t[1:])
        elif re.fullmatch(r"t\d+", t):
            cfg["translate"] = int(t[1:]) / 100.0
        elif re.fullmatch(r"r\d+", t):
            cfg["reprompt_after"] = int(t[1:])
        elif re.fullmatch(r"w\d+(\.\d+)?", t):
            cfg["wscale"] = float(t[1:])
        elif t == "g":
            cfg["grow"] = True
        elif t == "v":
            cfg["vlm_first"] = True
        elif t == "ra":
            cfg["reinit_mode"] = "add"
        elif t == "fs":
            cfg["fixed_size"] = "on"
        elif t == "fsa":
            cfg["fixed_size"] = "auto"
        elif t == "pa":
            cfg["patch"] = "auto"
        elif t == "pk":
            cfg["patch"] = "given"
        elif t == "p":
            cfg["patch"] = "on"
        elif t == "fr":
            cfg["full_restart"] = True
        elif t in ("L", "B", "S"):
            cfg["sam2_size"] = t.lower()
        elif re.fullmatch(r"m\d+", t):
            cfg["min_win"] = int(t[1:])
        elif t == "cv":        # EndoVis: instrument adapter trained without the video of the unit (video-level CV)
            cfg["inst_cv"] = True
        elif t in ("Esamurai", "Edam4sam"):   # cycle 4: object engine run by run_engine_conf.py
            cfg["engine_src"] = t[1:]
        elif t in ("Eduo", "Eduos"):          # cycle 5: DAM4SAM + SAMURAI; the VLM (Eduo) or the object score (Eduos) decides
            cfg.update(engine_src="dam4sam", arbiter="vlm" if t == "Eduo" else "score")
        else:
            raise ValueError(f"{name}: unknown token {t}")
    return cfg


# Video-level cross-validation of the instrument adapter on EndoVis 2017 (token "cv"): every test instance
# is tracked with an adapter trained on frames 0-224 of the six other training videos; video 10 is unseen
# by every adapter and keeps the adapter trained on all eight videos.
EV_CV = {1: "instrument_EVcv12", 2: "instrument_EVcv12", 3: "instrument_EVcv34", 4: "instrument_EVcv34",
         5: "instrument_EVcv56", 6: "instrument_EVcv56", 7: "instrument_EV16", 8: "instrument_EV16", 10: "instrument_EV17"}


def load_auto_decisions():
    """Category and kind inferred by the base VLM from the initialization frame (results/auto_decisions_vlm.json)."""
    return json.load(open(os.path.join(RESULTS, "auto_decisions_vlm.json")))


class _NoVLM:
    """Stands in for the VLM when SAM 2.1 runs alone: never re-anchors."""
    def detect_around(self, img, ref):
        return None, "none"


def main(unit_set, rule, config, domain):
    cfg = parse_config(config)
    units = get_units(unit_set)
    sfx = "_sr" if cfg["sr_adapters"] else ""
    inst = ("instrument_EV16" if unit_set.endswith("_dev") else "instrument_EV17") + sfx
    sel = None
    if domain == "auto":
        sel = json.load(open(os.path.join(RESULTS, f"selection_{'trackves20' if unit_set == 'trackves60' else unit_set}.json")))
    dec = load_auto_decisions()[unit_set] if domain == "autoq" else None

    def inst_for(u):
        return EV_CV[u["meta"]["video"]] + sfx if cfg["inst_cv"] and u["dataset"] in ("endovis", "endovis_dev") else inst
    tag = f"v2_{unit_set}_{rule}_{config}_{domain}"
    out_path = os.path.join(RESULTS, tag + ".json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    todo = [u for u in units if u["seq"] not in out]
    if not todo:
        print(f"{tag} MEAN={np.mean([v['iou'] for v in out.values()]):.3f} (complete)", flush=True)
        return
    model = proc = fresh = None

    def ensure_model():
        """The VLM is loaded on first use; units tracked by the patch engine never need it."""
        nonlocal model, proc, fresh
        if model is not None:
            return
        needed = sorted({tissue_adapter_for(u, rule) + sfx for u in units} | {inst_for(u) for u in units} | {inst})
        model, proc = vt.load_model(adapters=tuple(needed), trainable=cfg["adapt"] != "none",
                                    adapter_paths={n: adapter_dir(n) for n in needed})
        if cfg["adapter"] == "fresh":
            vt.add_fresh_adapter(model, "fresh")
            fp = vt.lora_params(model, "fresh")
            fresh = {"params": fp, "backup": [p.detach().clone() for p in fp]}

    for u in todo:
        if domain == "autoq":      # category and kind both inferred by the VLM
            u = dict(u)
            dom = dec[u["seq"]]["category"]
            u["kind"] = dec[u["seq"]]["kind"]
        else:
            dom = sel[u["seq"]]["S1"] if domain == "auto" else domain
        prompt = PROMPT_VARIANTS[dom]["P0"]
        rec = {"domain": dom, "truth": u["domain"], "config": config, "cfg": cfg}
        handle, vlm = None, None
        patch_unit = False
        if cfg["hybrid"] or cfg["sam2only"]:
            probe = t2.HybridTracker(None, patch=cfg["patch"], domain=dom)
            im0 = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
            patch_unit = probe.is_patch(u, im0.shape[1], im0.shape[0])
        if not cfg["sam2only"] and not patch_unit:
            ensure_model()
            adapter = "fresh" if cfg["adapter"] == "fresh" else (tissue_adapter_for(u, rule) + sfx if dom == "tissue" else inst_for(u))
            model.set_adapter(adapter)
            rec["adapter"] = adapter
            if cfg["adapt"] != "none":
                im0 = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
                seed = zlib.crc32(u["seq"].encode())
                views = t2.make_views_sr(im0, u["init_box"], MODE_OF[cfg["adapt"]], K, seed, cfg["scale"], cfg["side"],
                                         translate=cfg["translate"])
                handle = vt.adapt(model, proc, adapter, dom, views, cfg["steps"], LR, seed=seed, prompt=prompt)
                rec.update(adapt_seconds=handle["seconds"], adapt_losses=handle["losses"])
            vlm = t2.SearchRegionTracker(model, proc, dom, prompt, cfg["scale"], cfg["side"],
                                         zeroshot=cfg["adapter"] == "zeroshot")
        if cfg["hybrid"] or cfg["sam2only"]:
            hy = t2.HybridTracker(vlm, cfg["lost_rule"], cfg["check_every"], cfg["confirm"],
                                  engine=cfg["engine"], reprompt_after=cfg["reprompt_after"], wscale=cfg["wscale"],
                                  grow=cfg["grow"], vlm_first=cfg["vlm_first"], reinit_mode=cfg["reinit_mode"],
                                  fixed_size=cfg["fixed_size"], patch=cfg["patch"], domain=dom,
                                  full_restart=cfg["full_restart"], sam2_size=cfg["sam2_size"], min_win=cfg["min_win"],
                                  lazy_full=unit_set.endswith("_long"),
                                  engine_src=(os.path.join(RESULTS, f"engine_{cfg['engine_src']}_{unit_set}.json") if cfg["engine_src"] else None),
                                  engine_src2=(os.path.join(RESULTS, f"engine_samurai_{unit_set}.json") if cfg["arbiter"] else None),
                                  arbiter=cfg["arbiter"])
            pred, modes, (W, H), sec, info = hy.track(u)
            raw = {f: list(b) for f, b in pred.items()}
            rec.update(info)
        else:
            raw, modes, (W, H), sec_total, n = vlm.track(u)
            sec = sec_total / max(1, n)
            pred = t2.hold_last(raw, u["init_box"])
        vals = [vt.iou(pred.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]
        rec.update(iou=float(np.mean(vals)), per_frame_iou=vals, sec_per_frame=sec, frame_size=[W, H],
                   raw={str(k): (list(v) if v is not None else None) for k, v in raw.items()},
                   pred={str(k): list(v) for k, v in pred.items()}, modes={str(k): v for k, v in modes.items()})
        if handle is not None:
            vt.restore(handle)
        if fresh is not None:
            vt.restore(fresh)
        out[u["seq"]] = rec
        json.dump(out, open(out_path, "w"))
        md = {m: sum(1 for v in modes.values() if v == m) for m in set(modes.values())}
        print(f"{tag} {u['seq']:26s} IoU={rec['iou']:.3f} ({sec:.2f}s/frame, adapt {rec.get('adapt_seconds', 0):.0f}s) {md}", flush=True)
    print(f"{tag} MEAN={np.mean([v['iou'] for v in out.values()]):.3f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
