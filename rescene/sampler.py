"""Loading (Wan2.1-VACE base + ReScene weights, text encoder, VAE) and sampling (flow matching, UniPC, classifier-free guidance on text)."""
import json
import os

import torch

from . import model as CTP
from . import wan_patch as MM

DEFAULTS = {"steps": 25, "guide": 5.0, "shift": 16.0, "route": "box"}


# --------------------------------------------------------------------------------------------------------------------------- weights
def read_weights(path, trusted=False):
    """ReScene weight file -> (state dict, cfg or None).
    .safetensors (cfg as JSON in the metadata), or a torch file {"state": tensors, "cfg": dict} read with weights_only=True.
    trusted=True also reads a raw training checkpoint through pickle: only for files you made yourself."""
    if str(path).endswith(".safetensors"):
        from safetensors import safe_open
        state = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            for k in f.keys():
                state[k] = f.get_tensor(k)
        return state, (json.loads(meta["cfg"]) if meta.get("cfg") else None)
    ck = torch.load(path, map_location="cpu", weights_only=not trusted)
    if not isinstance(ck, dict):
        raise ValueError(f"{path}: expected a dict with the key 'state'")
    state = ck["state"] if isinstance(ck.get("state"), dict) else ck
    state = {k: v for k, v in state.items() if torch.is_tensor(v)}
    return state, (ck.get("cfg") if isinstance(ck.get("cfg"), dict) else None)


def write_weights(path, state, cfg):
    state = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    if str(path).endswith(".safetensors"):
        from safetensors.torch import save_file
        save_file(state, str(path), metadata={"cfg": json.dumps(cfg), "format": "pt"})
    else:
        torch.save({"state": state, "cfg": cfg}, path)


def lora_rank_of(state):
    for k, v in state.items():
        if k.endswith(".A"):
            return int(v.shape[0])
    return 0


def attach(model, state, cfg):
    """ReScene control module + weights on a (LoRA-wrapped) VaceWanModel -> load report"""
    CTP.install_ctp(model, cfg)
    rep = CTP.load_ctp(model, state, strict=True)
    model.requires_grad_(False)
    model.eval()
    return rep


def load_generator(base_dir, weights, dev, wan_repo=None, trusted=False):
    """base_dir: the Wan2.1-VACE weight folder (diffusion weights + config.json).  -> (model, info)"""
    state, cfg = read_weights(weights, trusted)
    model, _, info = MM.load_model(base_dir, dev, lora_rank=lora_rank_of(state), wan_repo=wan_repo)
    rep = attach(model, state, cfg)
    info.update(cfg=dict(model.ctp.cfg), tensors_loaded=rep["loaded"], gates=CTP.gate_norms(model))
    return model, info


def load_vae(base_dir, dev, wan_repo=None):
    MM.import_wan(wan_repo)
    from wan.modules.vae import WanVAE
    return WanVAE(vae_pth=os.path.join(base_dir, "Wan2.1_VAE.pth"), device=dev)


def encode_text(base_dir, texts, dev, negative=MM.NEG, wan_repo=None):
    """one umT5 embedding per shot caption + the negative prompt; the encoder is freed afterwards.  -> {"shots": [...], "neg": tensor}"""
    MM.import_wan(wan_repo)
    from wan.modules.t5 import T5EncoderModel
    t5 = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=dev,
                        checkpoint_path=os.path.join(base_dir, "models_t5_umt5-xxl-enc-bf16.pth"),
                        tokenizer_path=os.path.join(base_dir, "google", "umt5-xxl"))
    with torch.no_grad():
        out = {"shots": [t5([t], dev)[0].float().cpu() for t in texts], "neg": t5([negative], dev)[0].float().cpu()}
    del t5
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# -------------------------------------------------------------------------------------------------------------------------- sampling
def initial_noise(model, rec, seed, dev):
    lens = [int(n) for n in rec["latent_lens"]]
    H, W = model.ctp.cfg["frame_hw"]
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return torch.randn([16, sum(lens), H // 8, W // 8], generator=g, device=dev, dtype=torch.float32), lens, g


def sample(model, rec, dev, seed=42, steps=DEFAULTS["steps"], guide=DEFAULTS["guide"], shift=DEFAULTS["shift"], route=DEFAULTS["route"],
           progress=None):
    """all shots of the scene are denoised jointly.  -> (latents [16, sum(latent_lens), h, w], latent_lens)"""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    sch = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    sch.set_timesteps(steps, device=dev, shift=shift)
    lat, lens, g = initial_noise(model, rec, seed, dev)
    texts = [t.to(dev) for t in rec["text"]["shots"]]
    negs = [rec["text"]["neg"].to(dev)] * len(texts)
    cond = {"z_ref": [z.to(dev).float() for z in rec["z_ref"]], "cam": rec.get("cam"), "z_pal": rec.get("z_pal"), "prefix_seed": int(seed)}
    with torch.no_grad():
        for i, t in enumerate(sch.timesteps):
            tt = t.to(dev).float()
            xs = list(torch.split(lat, lens, dim=1))
            pc = CTP.forward_ctp(model, rec, xs, tt, texts, cond, route=route)
            pu = CTP.forward_ctp(model, rec, xs, tt, negs, cond, route=route)
            pred = torch.cat([u.float() + guide * (c.float() - u.float()) for c, u in zip(pc, pu)], 1)
            lat = sch.step(pred.unsqueeze(0), t, lat.unsqueeze(0), return_dict=False, generator=g)[0].squeeze(0)
            if progress:
                progress(i + 1, len(sch.timesteps))
    return lat, lens


def decode_shots(vae, lat, lens, seg_frames):
    """each shot is decoded on its own -> list of uint8 [frames of the shot, H, W, 3]"""
    out, pos = [], 0
    with torch.no_grad():
        for k, n in enumerate(lens):
            v = vae.decode([lat[:, pos:pos + n]])[0]
            v = v.float().clamp(-1, 1).add(1).mul(127.5).permute(1, 2, 3, 0).byte().cpu().numpy()
            assert v.shape[0] == 1 + 4 * (n - 1), (v.shape, n)
            out.append(v[:seg_frames[k]])
            pos += n
    return out
