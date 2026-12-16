"""ReScene inference: a scene folder (scene.json + reference images) -> one video per shot and the whole scene.

  python inference.py --scene examples/dialogue --out outputs/dialogue \
      --wan_repo /path/to/Wan2.1 --base /path/to/Wan2.1-VACE-14B --ckpt /path/to/rescene_14b.safetensors

  python inference.py --scene examples/dialogue --out outputs/dialogue --guidance_only     # blocking guidance and palettes only, no weights
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from rescene import __version__
from rescene import io as IO
from rescene import palette as PAL
from rescene import sampler as S
from rescene import scene as SC

FPS = 16
TRAIN_FRAMES = 81


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser(description="ReScene inference")
    ap.add_argument("--scene", required=True, help="scene folder (with scene.json) or a scene .json file, see docs/SCENE_FORMAT.md")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--wan_repo", default=None, help="clone of https://github.com/Wan-Video/Wan2.1 (or set WAN_REPO)")
    ap.add_argument("--base", default=None, help="Wan2.1-VACE-14B weight folder")
    ap.add_argument("--ckpt", default=None, help="ReScene weights (.safetensors or .pt)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=S.DEFAULTS["steps"])
    ap.add_argument("--guide", type=float, default=S.DEFAULTS["guide"], help="classifier-free guidance scale on the captions")
    ap.add_argument("--shift", type=float, default=S.DEFAULTS["shift"], help="flow shift of the sampler")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--guidance_only", action="store_true", help="render the guidance videos and palette images, then stop (needs no weights)")
    ap.add_argument("--trusted_ckpt", action="store_true", help="allow a pickled training checkpoint as --ckpt (only for files you made yourself)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    scene = SC.load_scene(a.scene)
    caps = SC.captions(scene)
    pals = SC.palettes(scene)
    n_frames = sum(int(sh["frames"]) for sh in scene["shots"])
    log(f"scene '{scene['name']}': {len(scene['shots'])} shots, {n_frames} frames, {len(scene.get('actors') or {})} actors")
    if n_frames != TRAIN_FRAMES:
        log(f"note: the model was trained on scenes of {TRAIN_FRAMES} frames in total; this scene has {n_frames}")
    for si, c in enumerate(caps):
        log(f"caption {si}: {c}")

    shots, renders = SC.render_guidance(scene, log)
    for si, r in enumerate(renders):
        IO.write_mp4(os.path.join(a.out, f"guidance_shot_{si}.mp4"), r["guide"], FPS)
        if pals is not None:
            IO.write_image(os.path.join(a.out, f"palette_shot_{si}.png"), PAL.render_full(pals[si]["lab"], pals[si]["w"]))
    run = {"rescene": __version__, "scene": scene["name"], "base_scene": scene.get("base"), "captions": caps,
           "frames": [int(s["frames"]) for s in shots], "fps": FPS, "depth_median": [s["depth_median"] for s in shots],
           "camera_condition": [s["camera_condition"] for s in shots], "palette": pals is not None,
           "guidance": [{k: r["meta"][k] for k in ("grid", "zrange", "floor_share", "box_share")} for r in renders]}

    def save_run():
        with open(os.path.join(a.out, "run.json"), "w", encoding="utf-8") as f:
            json.dump(run, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    if a.guidance_only:
        save_run()
        log(f"guidance written to {a.out}")
        return
    if not a.base or not a.ckpt:
        ap.error("--base and --ckpt are needed for generation (or pass --guidance_only)")

    dev = torch.device(a.device)
    t0 = time.time()
    log("text encoder")
    text = S.encode_text(a.base, caps, dev, wan_repo=a.wan_repo)
    log("VAE, conditions")
    vae = S.load_vae(a.base, dev, a.wan_repo)
    rec = SC.build_record(scene, shots, renders, vae, text, dev)
    log("diffusion model")
    model, info = S.load_generator(a.base, a.ckpt, dev, a.wan_repo, a.trusted_ckpt)
    if tuple(info["cfg"]["frame_hw"]) != (480, 832):
        raise ValueError(f"the weights expect frames of {info['cfg']['frame_hw']}, this script renders 480 x 832")
    log(f"sampling: seed {a.seed}, {a.steps} steps, guidance {a.guide}, shift {a.shift}, latent lengths {rec['latent_lens']}")
    lat, lens = S.sample(model, rec, dev, a.seed, a.steps, a.guide, a.shift,
                         progress=lambda i, n: log(f"  step {i}/{n}") if i == 1 or i % 5 == 0 or i == n else None)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    vids = S.decode_shots(vae, lat, lens, rec["seg_frames"])
    for si, v in enumerate(vids):
        IO.write_mp4(os.path.join(a.out, f"shot_{si}.mp4"), v, FPS)
    IO.write_mp4(os.path.join(a.out, "scene.mp4"), np.concatenate(vids, 0), FPS)
    run.update(seed=a.seed, steps=a.steps, guide=a.guide, shift=a.shift, weights=os.path.basename(a.ckpt), latent_lens=lens,
               references=[{k: r[k] for k in ("kind", "actor", "shot")} for r in rec["refs"]], routing=rec["route_override"]["info"],
               model={k: info[k] for k in ("dim", "num_layers", "lora_rank", "tensors_loaded")}, seconds=round(time.time() - t0, 1))
    save_run()
    log(f"done: {a.out}/scene.mp4")


if __name__ == "__main__":
    main()
