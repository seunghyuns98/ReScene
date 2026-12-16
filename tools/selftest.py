"""CPU self-test of the ReScene inference path with a tiny random model: no weights, no GPU, about one minute.

  python tools/selftest.py --wan_repo /path/to/Wan2.1

Checked:      scene parsing and guidance rendering of the examples (including the edit path), the record builder, reference routing
              (grouped attention against the dense mask), the joint multi-shot forward pass (shapes, finite values, and that the output
              reacts to the camera, the palette, the guidance, the references, the routing and the captions), a 2-step sampling loop,
              decoding and video writing, the weight-file round trip and tools/export_weights.py.
Not checked:  anything about the real model.  The network is a 2-layer random VaceWanModel, the VAE is a pooling stub with the same
              shapes, and the text embeddings are random numbers."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from rescene import io as IO  # noqa: E402
from rescene import model as CTP  # noqa: E402
from rescene import sampler as S  # noqa: E402
from rescene import scene as SC  # noqa: E402
from rescene import wan_patch as MM  # noqa: E402

HW = (96, 160)  # frame size of the tiny model: token grid 6 x 10
TINY = dict(vace_layers=[0, 1], vace_in_dim=96, dim=96, ffn_dim=128, num_heads=2, num_layers=2, text_dim=32, text_len=16, freq_dim=32)
CFG = {"cam_blocks": [0], "frame_hw": HW, "plucker_res": (24, 40), "swatch_hw_tokens": (6, 10), "dim": 96, "heads": 2, "head_dim": 48,
       "cam_hidden": 64}
RANK = 4
T0 = time.time()


def ok(msg):
    print(f"[{time.time() - T0:6.1f} s] ok  {msg}", flush=True)


class StubVAE:
    """stands in for the Wan VAE with the same shapes: 16 channels, 8 x in space, 4 x in time after the first frame"""
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.mix = torch.randn(16, 3, generator=g) * 0.5
        self.unmix = torch.linalg.pinv(self.mix)

    def encode(self, videos):
        out = []
        for v in videos:
            x = F.avg_pool2d(v.float().cpu().permute(1, 0, 2, 3), 8)  # [T, 3, h, w]
            n = (x.shape[0] - 1) // 4
            assert x.shape[0] == 1 + 4 * n, f"the VAE takes 4n + 1 frames, got {x.shape[0]}"
            x = torch.cat([x[:1]] + [x[1 + 4 * j:5 + 4 * j].mean(0, keepdim=True) for j in range(n)], 0)
            out.append(torch.einsum("kc,tchw->kthw", self.mix, x))
        return out

    def decode(self, zs):
        out = []
        for z in zs:
            x = torch.einsum("ck,kthw->cthw", self.unmix, z.float().cpu())
            x = torch.cat([x[:, :1]] + [x[:, j:j + 1].expand(-1, 4, -1, -1) for j in range(1, x.shape[1])], 1)
            out.append(F.interpolate(x.permute(1, 0, 2, 3), scale_factor=8, mode="nearest").permute(1, 0, 2, 3).clamp(-1, 1))
        return out


def install_wan(wan_repo):
    """the Wan2.1 code asks for the current CUDA device while it is imported: answer 0 on a machine without one"""
    if torch.cuda.is_available():
        return MM.install(wan_repo)
    orig = torch.cuda.current_device
    torch.cuda.current_device = lambda: 0
    try:
        return MM.install(wan_repo)
    finally:
        torch.cuda.current_device = orig


def tiny_base(seed):
    from wan.modules.vace_model import VaceWanModel
    torch.manual_seed(seed)
    model = VaceWanModel(**TINY)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():  # Wan zero-initialises the output head and the VACE projections: give them values so that every path counts
        for n, p in model.named_parameters():
            if not n.endswith(".bias") and not bool(p.any()):
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    model.requires_grad_(False)
    return model.eval()


def tiny_trained(seed):
    """tiny base + LoRA + control module, with random values where training would have put some"""
    model = tiny_base(seed)
    MM.add_lora(model, RANK)
    CTP.install_ctp(model, CFG)
    CTP.convert_vace_sa_full(model, merge=False)
    g = torch.Generator().manual_seed(seed + 2)
    full = 0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(".B") or (n.startswith("ctp.") and not bool(p.any())):  # LoRA B, gates, phase maps, palette type embeddings
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            elif n.startswith("vace_blocks.") and ".self_attn." in n and n.split(".")[-2] in ("q", "k", "v", "o"):
                p.add_(torch.randn(p.shape, generator=g) * 0.02)
                full += 1
    assert full == 2 * 4 * 2, full  # 2 VACE blocks x (q, k, v, o) x (weight, bias) stored in full
    model.requires_grad_(False)
    return model.eval()


def write_refs(folder):
    """synthetic reference images for the example scene (the repository ships none)"""
    os.makedirs(folder, exist_ok=True)
    for name, color in (("actor_A", (40, 90, 200)), ("actor_B", (200, 70, 50))):
        img = np.full((480, 300, 3), 255, np.uint8)
        cv2.ellipse(img, (150, 110), (45, 60), 0, 0, 360, (220, 180, 150), -1)
        cv2.rectangle(img, (70, 170), (230, 470), color, -1)
        IO.write_image(os.path.join(folder, name + ".png"), img)
    yy, xx = np.mgrid[0:480, 0:832]
    for i in range(3):
        img = np.stack([(xx / 832 * 180 + 30 * i), (yy / 480 * 160 + 20), np.full_like(xx, 60 + 50 * i, dtype=np.float64)], -1)
        IO.write_image(os.path.join(folder, f"background_{i}.png"), img.clip(0, 255).astype(np.uint8))


def forward(model, rec, xs, t, cond=None, route="box", contexts=None, rec_over=None, aux=False):
    c = {"z_ref": rec["z_ref"], "cam": rec["cam"], "z_pal": rec["z_pal"], "prefix_seed": 0}
    c.update(cond or {})
    r = dict(rec, **(rec_over or {}))
    with torch.no_grad():
        out = CTP.forward_ctp(model, r, xs, t, contexts or rec["text"]["shots"], c, route=route, return_aux=aux)
    return (torch.cat(out[0], 1), out[1]) if aux else torch.cat(out, 1)


def main():
    ap = argparse.ArgumentParser(description="ReScene CPU self-test (tiny random model)")
    ap.add_argument("--wan_repo", default=None, help="clone of https://github.com/Wan-Video/Wan2.1 (or set WAN_REPO)")
    ap.add_argument("--keep", default=None, help="keep the test outputs in this folder")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*CUDA is not available.*")
    warnings.filterwarnings("ignore", category=FutureWarning)
    install_wan(a.wan_repo)
    dev = torch.device("cpu")
    tmp = a.keep or tempfile.mkdtemp(prefix="rescene_selftest_")
    os.makedirs(tmp, exist_ok=True)
    ex = os.path.join(tmp, "examples")
    if os.path.isdir(ex):
        shutil.rmtree(ex)
    shutil.copytree(os.path.join(ROOT, "examples"), ex)
    write_refs(os.path.join(ex, "dialogue", "refs"))

    # ---- scenes and guidance
    scene = SC.load_scene(os.path.join(ex, "dialogue"))
    caps = SC.captions(scene)
    assert len(caps) == 3 and caps[0].startswith("Actor A. Actor B. Now: "), caps
    shots, renders = SC.render_guidance(scene)
    frames = [int(sh["frames"]) for sh in scene["shots"]]
    for s, r, T in zip(shots, renders, frames):
        assert r["guide"].shape == (T, 480, 832, 3) and r["guide"].dtype == np.uint8, r["guide"].shape
        assert r["aid"].shape == (T, 480, 832) and r["meta"]["box_share"] > 0
        assert abs(float(np.linalg.norm(s["c2w"][0, :3, 3]))) < 1e-9, "the shot frame starts at the camera"
    ok(f"example scene: {len(shots)} shots, {sum(frames)} frames, guidance rendered")
    for name in ("dialogue_camera_edit", "dialogue_blocking_edit"):
        esc = SC.load_scene(os.path.join(ex, name))
        _, er = SC.render_guidance(esc)
        assert not np.array_equal(er[0]["guide"], renders[0]["guide"]), f"{name}: the edited shot must differ"
        for si in (1, 2):
            assert np.array_equal(er[si]["guide"], renders[si]["guide"]), f"{name}: unedited shot {si} must stay identical"
        ok(f"{name}: edited shot changes, the other shots render identically (grid and shading locked to the base scene)")
    # per-frame arrays (the form an estimator delivers) must give the same picture as the keys they were sampled from
    sh0, n0 = scene["shots"][0], frames[0]
    K0, c2w0 = SC.camera_arrays(sh0["camera"], n0, scene)
    np.savez(os.path.join(ex, "dialogue", "camera_0.npz"), K=K0, c2w=c2w0)
    people = {}
    for letter, spec in sh0["people"].items():
        tr = SC.track_arrays(spec, n0, scene)
        np.savez(os.path.join(ex, "dialogue", f"person_{letter}_0.npz"), yaw=np.where(tr["unknown"], np.nan, tr["yaw"]), present=tr["present"],
                 body_center=tr["body_c"], body_extents=tr["body_e"], head_center=tr["head_c"], head_extents=tr["head_e"])
        people[letter] = {"file": f"person_{letter}_0.npz"}
    _, fr = SC.render_guidance(dict(scene, shots=[dict(sh0, camera={"file": "camera_0.npz"}, people=people)]))
    assert np.array_equal(fr[0]["guide"], renders[0]["guide"]), "camera / people files must render like the keys they were sampled from"
    ok("camera and people given as per-frame arrays (.npz) render identically")

    # ---- record
    vae = StubVAE()
    g = torch.Generator().manual_seed(3)
    text = {"shots": [torch.randn(5 + i, TINY["text_dim"], generator=g) for i in range(3)], "neg": torch.randn(4, TINY["text_dim"], generator=g)}
    rec = SC.build_record(scene, shots, renders, vae, text, dev, frame_hw=HW)
    lens = rec["latent_lens"]
    tok = (HW[0] // 16) * (HW[1] // 16)
    assert rec["seg_frames"] == frames and lens == [1 + int(np.ceil((T - 1) / 4)) for T in frames], (rec["seg_frames"], lens)
    assert [r["kind"] for r in rec["refs"]] == ["actor", "actor", "background", "background", "background"]
    assert all(tuple(z.shape) == (16, 1, HW[0] // 8, HW[1] // 8) for z in rec["z_ref"] + rec["z_pal"])
    assert all(tuple(z.shape) == (16, n, HW[0] // 8, HW[1] // 8) for z, n in zip(rec["z_ctrl"], lens))
    assert all(c["K"].shape[0] == 4 * (n - 1) + 1 == c["c2w"].shape[0] for c, n in zip(rec["cam"], lens))
    tm = rec["route_override"]["tok_mask"]
    assert tuple(tm.shape) == (sum(lens) * tok, 5), tm.shape
    b = [0, lens[0] * tok, (lens[0] + lens[1]) * tok, sum(lens) * tok]
    for si in range(3):
        for r in range(2, 5):  # a background reference is seen by its own shot only
            assert bool(tm[b[si]:b[si + 1], r].all()) == (r - 2 == si) and bool(tm[b[si]:b[si + 1], r].any()) == (r - 2 == si)
    assert tm[b[0]:b[1], 0].any() and tm[b[0]:b[1], 1].any() and not tm[b[0]:b[1], 0].all(), "actors are routed by their boxes"
    assert tm[b[1]:b[2], 0].any() and not tm[b[1]:b[2], 1].any() and tm[b[2]:b[3], 1].any() and not tm[b[2]:b[3], 0].any()
    ok(f"record: latent lengths {lens}, 5 references, routing mask {tuple(tm.shape)}")

    # ---- forward
    model = tiny_trained(0)
    xs = [torch.randn(16, n, HW[0] // 8, HW[1] // 8, generator=g) for n in lens]
    t = torch.tensor(700.0)
    out, aux = forward(model, rec, xs, t, aux=True)
    assert tuple(out.shape) == (16, sum(lens), HW[0] // 8, HW[1] // 8) and bool(torch.isfinite(out).all()), out.shape
    assert torch.equal(out, forward(model, rec, xs, t)), "the forward pass must be deterministic"
    L = aux["layout"]
    assert L.seq == (5 + sum(lens) + 3) * tok and CTP.STATS["cam_residual_calls"] == len(CFG["cam_blocks"])
    groups, _ = L.attn_groups("cpu", L.seq)
    dense = L.attn_mask("cpu", L.seq)[0, 0]
    for qi, ki in groups:
        want = torch.zeros(len(qi), L.seq, dtype=torch.bool)
        want[:, ki] = True
        assert torch.equal(dense[qi], want), "grouped attention differs from the dense routing mask"
    ok(f"forward: {L.seq} tokens, {len(groups)} attention groups = dense routing mask, output {tuple(out.shape)} finite")

    cam2 = [dict(c, c2w=c["c2w"].clone()) for c in rec["cam"]]
    cam2[0]["c2w"][:, 0, 3] += 0.2 * torch.linspace(0, 1, cam2[0]["c2w"].shape[0])
    variants = {
        "camera path": dict(cond={"cam": cam2}),
        "camera dropped": dict(cond={"cam": None}),
        "palette colors": dict(cond={"z_pal": [-z for z in rec["z_pal"]]}),
        "palette dropped": dict(cond={"z_pal": None}),
        "guidance": dict(rec_over={"z_ctrl": [z.flip(-1) for z in rec["z_ctrl"]]}),
        "references": dict(cond={"z_ref": [-z for z in rec["z_ref"]]}),
        "routing off": dict(route="none"),
        "captions": dict(contexts=[rec["text"]["neg"]] * 3),
    }
    diffs = {}
    for name, kw in variants.items():
        o2 = forward(model, rec, xs, t, **kw)
        diffs[name] = float((o2 - out).abs().mean() / out.abs().mean())
        assert bool(torch.isfinite(o2).all()) and diffs[name] > 1e-5, f"the output does not react to: {name} ({diffs[name]:.2e})"
    ok("the output reacts to " + ", ".join(f"{k} ({v:.0e})" for k, v in diffs.items()))

    # ---- sampling, decoding, writing
    lat, lens2 = S.sample(model, rec, dev, seed=0, steps=2)
    assert lens2 == lens and tuple(lat.shape) == tuple(out.shape) and bool(torch.isfinite(lat).all())
    vids = S.decode_shots(vae, lat, lens, rec["seg_frames"])
    assert [v.shape for v in vids] == [(T, HW[0], HW[1], 3) for T in frames]
    IO.write_mp4(os.path.join(tmp, "scene.mp4"), np.concatenate(vids, 0), 16)
    back = IO.read_video(os.path.join(tmp, "scene.mp4"))
    assert back.shape == (sum(frames), HW[0], HW[1], 3), back.shape
    ok(f"sampling (2 steps), decoding, video writing: {back.shape[0]} frames")

    # ---- weight files
    sd = CTP.ctp_state_dict(model)
    cfg = dict(model.ctp.cfg)
    torch.save({"state": sd, "cfg": cfg, "step": 2, "optimizer": {"lr": 1e-4}}, os.path.join(tmp, "train_ckpt.pt"))
    p = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "tools", "export_weights.py"), "--ckpt", os.path.join(tmp, "train_ckpt.pt"),
                        "--out", os.path.join(tmp, "exported.safetensors")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    S.write_weights(os.path.join(tmp, "weights.safetensors"), sd, cfg)
    S.write_weights(os.path.join(tmp, "weights.pt"), sd, cfg)
    for fn in ("exported.safetensors", "weights.safetensors", "weights.pt"):
        state, cfg2 = S.read_weights(os.path.join(tmp, fn))
        assert set(state) == set(sd) and all(torch.equal(state[k], sd[k]) for k in sd), fn
        m2 = tiny_base(0)
        MM.add_lora(m2, S.lora_rank_of(state))
        rep = S.attach(m2, state, cfg2)
        assert rep["loaded"] == len(sd) and not rep["missing"] and not rep["unexpected"], rep
        assert torch.equal(forward(m2, rec, xs, t), out), f"{fn}: a reloaded model must give the same output"
    ok(f"weight files: {len(sd)} tensors, .safetensors / .pt / export tool reload to identical outputs")

    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST PASSED" + (f" (outputs kept in {tmp})" if a.keep else ""))


if __name__ == "__main__":
    main()
