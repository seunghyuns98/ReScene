"""ReScene control path on top of the joint multi-shot Wan2.1-VACE path (wan_patch.py): camera branch, palette items, reference routing.

Naming: the control module is called `ctp` (camera / text / palette) and the palette item a `swatch` in the code.  The names are kept
because the released weights use them as state-dict keys (`ctp.*`, `*.A` / `*.B` for LoRA, `vace_blocks.N.self_attn.{q,k,v,o}.*`).

Physical token order of one sample:  [refs R x 1560][shot 0: n0 x 1560][shot 1] ... [palette item of shot s, only shots whose palette
is present, in shot order]   (1560 = 30 x 52 token grid of a 480 x 832 frame; palette item = z_pal [16,1,60,104] -> patch (1,2,2) ->
cfg['swatch_hw_tokens'] = 30 x 52 tokens)
RoPE (t, h, w):  ref r -> (r, grid);  reserved palette slot of shot s -> t = R + s;
                 shot s latent j -> (R + S_slots + sum_{s'<s} n_s' + j + 0.5 s, grid).  S_slots = number of shots (reserved even when the
                 palette is dropped, so a shot's t-index never depends on it).
Self-attention keys (every self-attention, main + VACE):  ref queries -> refs + all video (no palette);  video queries of shot s ->
                 allowed refs (box routing: ref_access & tok_mask, routing.py) + all video of all shots + palette item of shot s;  palette
                 queries of shot s -> their own tokens only.  Implemented as an exact partition of the queries (grouped SDPA).
Cross-attention: ref tokens -> caption 0, shot s tokens and palette s tokens -> caption s (wan_patch ms_cross over Layout.ranges).
Camera (video tokens only; refs and palette items get none):  Pluecker [o x d, d] at 120 x 208 per frame (K at 832 x 480 / 4, +0.5 pixel
                 centres, OpenCV, c2w from rec['cam'][s]) -> per latent j the 4 frames (j=0: frame 0 x 4; j>=1: 4j-3..4j of the PADDED
                 frame count) -> 24 ch (channel = c*4 + k) -> PixelUnshuffle(4) -> 384 ch on the 30 x 52 grid -> CamEncoder
                 (LN -> Linear 384->1024 -> SiLU -> Linear 1024->dim, + depthwise 3x3 residual per latent) -> c [N_video, dim] (fp32);
                 learned null vector e_null for shots with shot_valid False or when the camera is dropped (cond['cam'] None).
                 (1) main x_video += g_add * W_add(c) after patch embedding; (2) VACE c_video += g_vace * W_vace(c) after vace_patch_embedding;
                 (3) main blocks cfg['cam_blocks']: shot-local residual  o = o_glob + g_cam * e^{+i phi_vo} SDPA_shot(q e^{i phi_qk},
                 k e^{i phi_qk}, v e^{-i phi_vo}) added BEFORE the block's o projection (q, k, v = the block's own, after LoRA, RMSNorm and
                 narrative RoPE; phases on the 42 h/w complex channels of each head, phi = W SiLU(c), W zero-init, fp32).
Init: gates g_add / g_vace / g_cam, the phase maps W_qk / W_vo and the palette type embeddings e_pal / e_pal_v are zero, so an untrained
      control module leaves the joint multi-shot VACE path unchanged."""
import copy
import uuid
import warnings

import numpy as np
import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F

from . import wan_patch as MM

CTP_CFG = {  # defaults = the released Wan2.1-VACE-14B model; the 'cfg' stored with a checkpoint overrides them
    "version": "ctp_v1",
    "cam_blocks": list(range(0, 40, 2)),  # main blocks with the shot-local camera residual ([] = additive camera only)
    "plucker_res": (120, 208),
    "frame_hw": (480, 832),
    "swatch_hw_tokens": (30, 52),  # palette item = full-canvas palette image
    "dim": 5120, "heads": 40, "head_dim": 128,
    "cam_in": 384, "cam_hidden": 1024,
    "add_main": True, "add_vace": True,
    "swatch": True, "swatch_type_emb": True, "reserve_swatch_slots": True,
    "init_std": 0.02, "init_seed": 0,
}
STATS = {"ctp_self_calls": 0, "cam_residual_calls": 0, "groups": None}
_WARNED = set()


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(msg)
        print("CTP_WARNING", msg, flush=True)


# ----------------------------------------------------------------------------------------------------------------------------- layout
class CTPLayout(MM.Layout):
    """wan_patch.Layout + reserved palette RoPE slots + palette tail items + camera tokens (set per forward)"""
    def __init__(self, n_ref, shot_lens, hw, n_swatch_slots=0, swatch_shots=(), swatch_hw=(4, 7)):
        super().__init__(n_ref, shot_lens, hw)
        tok = self.hw[0] * self.hw[1]
        self.tok = tok
        self.n_slots = int(n_swatch_slots)
        self.swatch_hw = (int(swatch_hw[0]), int(swatch_hw[1]))
        self.swatch_shots = [int(s) for s in swatch_shots]
        assert all(0 <= s < len(self.shot_lens) for s in self.swatch_shots), self.swatch_shots
        assert not self.swatch_shots or self.n_slots >= len(self.shot_lens), "swatch items need their reserved RoPE slots"
        R = self.n_ref
        self.t_index = [float(i) for i in range(R)]
        pos = R + self.n_slots
        for si, n in enumerate(self.shot_lens):
            self.t_index += [pos + k + MM.PHASE * si for k in range(n)]
            pos += n
        self.N = self.n_lat * tok  # refs + video tokens (main grid)
        sw = self.swatch_hw[0] * self.swatch_hw[1]
        self.sw_tok = sw
        self.swatch_ranges = [(self.N + k * sw, self.N + (k + 1) * sw, s) for k, s in enumerate(self.swatch_shots)]
        self.ranges = self.ranges + self.swatch_ranges  # cross-attention: swatch of shot s -> context s
        self.seq = self.N + len(self.swatch_shots) * sw
        self.shot_tok = []
        p = R
        for n in self.shot_lens:
            self.shot_tok.append((p * tok, (p + n) * tok))
            p += n
        self.cam = None  # {"tokens": [N_video, dim] fp32} set per forward

    # -- routing ---------------------------------------------------------------------------------------------------------------------
    def _allow(self):
        """bool [N_video, R]: video token may see reference r (route None -> all)"""
        R, tok = self.n_ref, self.tok
        nV = self.N - R * tok
        if self.route is None:
            return torch.ones(nV, R, dtype=torch.bool)
        allow = torch.zeros(nV, R, dtype=torch.bool)
        pos = 0
        for si, n in enumerate(self.shot_lens):
            allow[pos:pos + n * tok, self.route["ref_access"][si]] = True
            pos += n * tok
        if self.route["mode"] == "box" and self.route["tok_mask"] is not None:
            tm = self.route["tok_mask"].bool()
            assert tm.shape == allow.shape, (tm.shape, allow.shape)
            allow &= tm
        return allow

    def _video_shot(self):
        out = torch.empty(self.N - self.n_ref * self.tok, dtype=torch.long)
        pos = 0
        for si, n in enumerate(self.shot_lens):
            out[pos:pos + n * self.tok] = si
            pos += n * self.tok
        return out

    def attn_groups(self, device, seq):
        """exact query partition for the key rules of the module docstring; groups without a palette item reproduce wan_patch.Layout.attn_groups"""
        key = ("ctp_groups", str(device), int(seq))
        if key in self._mask_cache:
            return self._mask_cache[key]
        assert int(seq) == self.seq, (seq, self.seq)
        R, tok, N = self.n_ref, self.tok, self.N
        sw = {s: torch.arange(a, e) for (a, e, s) in self.swatch_ranges}
        video_k = torch.arange(R * tok, N)
        groups = []
        if R:
            groups.append((torch.arange(0, R * tok), torch.arange(0, N)))
        allow = self._allow()
        codes = (allow.long() * (2 ** torch.arange(R))).sum(1) if R else torch.zeros(N, dtype=torch.long)
        shot_of = self._video_shot()
        swk = torch.tensor([s if s in sw else -1 for s in range(len(self.shot_lens))], dtype=torch.long)[shot_of]
        for c in torch.unique(codes).tolist():
            refs = [r for r in range(R) if (c >> r) & 1]
            rk = torch.cat([torch.arange(r * tok, (r + 1) * tok) for r in refs]) if refs else torch.zeros(0, dtype=torch.long)
            sel = codes == c
            for sv in torch.unique(swk[sel]).tolist():
                qi = torch.nonzero(sel & (swk == sv)).flatten() + R * tok
                keys = [rk, video_k] + ([sw[sv]] if sv >= 0 else [])
                groups.append((qi, torch.cat(keys)))
        for (a, e, s) in self.swatch_ranges:
            groups.append((torch.arange(a, e), torch.arange(a, e)))
        perm = torch.cat([g[0] for g in groups])
        assert perm.numel() == seq and torch.equal(torch.sort(perm).values, torch.arange(seq)), "groups must partition the queries"
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(seq)
        out = ([(g[0].to(device), g[1].to(device)) for g in groups], inv.to(device))
        self._mask_cache[key] = out
        return out

    def attn_mask(self, device, seq):
        """dense bool [1, 1, seq, seq] reference implementation of the same rules (tests only; O(seq^2) memory)"""
        key = ("ctp_dense", str(device), int(seq))
        if key in self._mask_cache:
            return self._mask_cache[key]
        assert int(seq) == self.seq
        R, tok, N = self.n_ref, self.tok, self.N
        m = torch.zeros(seq, seq, dtype=torch.bool)
        m[:R * tok, :N] = True  # ref queries: refs + video
        m[R * tok:N, R * tok:N] = True  # video -> all video
        if R:
            m[R * tok:N, :R * tok] = self._allow().repeat_interleave(tok, dim=1)
        for (a, e, s) in self.swatch_ranges:
            va, ve = self.shot_tok[s]
            m[va:ve, a:e] = True  # video of shot s -> its swatch
            m[a:e, a:e] = True  # swatch -> itself
        m = m.to(device)[None, None]
        self._mask_cache[key] = m
        return m

    def describe(self):
        d = super().describe()
        d.update(n_swatch_slots=self.n_slots, swatch_shots=self.swatch_shots, swatch_hw=self.swatch_hw, seq=self.seq,
                 shot_token_ranges=self.shot_tok, swatch_ranges=self.swatch_ranges, camera=None if self.cam is None else self.cam.get("info"))
        return d


# ----------------------------------------------------------------------------------------------------------------------------- modules
class CamEncoder(nn.Module):
    def __init__(self, cin=384, hid=1024, dim=1536, grid=(30, 52), std=0.02):
        super().__init__()
        self.grid = grid
        self.ln = nn.LayerNorm(cin)
        self.fc1 = nn.Linear(cin, hid)
        self.fc2 = nn.Linear(hid, dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.e_null = nn.Parameter(torch.randn(dim) * std)

    def forward(self, feats, n_lat):
        """feats [n_lat * H * W, cin] (token order f, h, w) -> [n_lat * H * W, dim]"""
        h = self.fc2(F.silu(self.fc1(self.ln(feats))))
        H, W = self.grid
        g = h.view(n_lat, H, W, -1).permute(0, 3, 1, 2)
        g = self.dw(g).permute(0, 2, 3, 1).reshape(h.shape)
        return h + g


class RoCE(nn.Module):
    """shot-local camera attention residual of one main block (GTA-style value / output rotation before the o projection)"""
    def __init__(self, dim=1536, heads=12, head_dim=128):
        super().__init__()
        c = head_dim // 2
        self.heads, self.head_dim = heads, head_dim
        self.n_hw = 2 * (c // 3)  # 42 complex channels (h 21 + w 21)
        self.n_t = c - self.n_hw  # 22 temporal complex channels (no phase)
        self.w_qk = nn.Linear(dim, heads * self.n_hw, bias=False)
        self.w_vo = nn.Linear(dim, heads * self.n_hw, bias=False)
        nn.init.zeros_(self.w_qk.weight)
        nn.init.zeros_(self.w_vo.weight)
        self.g_cam = nn.Parameter(torch.zeros(dim))

    def _rot(self, x, cos, sin):
        """x [b, ns, n, d] -> fp32, phases on the h/w complex channels (pairs (2c, 2c+1) = complex channel c, as Wan rope_apply)"""
        nt2 = 2 * self.n_t
        xt = x[..., :nt2].float()
        xh = x[..., nt2:].float().reshape(*x.shape[:-1], self.n_hw, 2)
        x0, x1 = xh[..., 0], xh[..., 1]
        y = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], -1).flatten(-2)
        return torch.cat([xt, y], -1)

    def residual(self, q, k, v, L):
        """q, k fp32 [b, s, n, d] after RoPE; v [b, s, n, d] -> g_cam * branch on the video tokens, zeros elsewhere, fp32 [b, s, n, d]"""
        STATS["cam_residual_calls"] += 1
        b, s, n, d = q.shape
        with torch.autocast("cuda", enabled=False):
            sc = F.silu(L.cam["tokens"].float())
            pqk = self.w_qk(sc).view(-1, n, self.n_hw)
            pvo = self.w_vo(sc).view(-1, n, self.n_hw)
            cq, sq, cv, sv = torch.cos(pqk), torch.sin(pqk), torch.cos(pvo), torch.sin(pvo)
            v0 = L.shot_tok[0][0]
            parts = [q.new_zeros(b, v0, n, d, dtype=torch.float32)]
            for (a, e) in L.shot_tok:
                ca, ce = a - v0, e - v0
                qs = self._rot(q[:, a:e], cq[ca:ce], sq[ca:ce]).to(torch.bfloat16)
                ks = self._rot(k[:, a:e], cq[ca:ce], sq[ca:ce]).to(torch.bfloat16)
                vs = self._rot(v[:, a:e], cv[ca:ce], -sv[ca:ce]).to(torch.bfloat16)
                os_ = F.scaled_dot_product_attention(qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2)).transpose(1, 2)
                parts.append(self._rot(os_, cv[ca:ce], sv[ca:ce]) * self.g_cam.view(n, d))
            tail = s - L.shot_tok[-1][1]
            if tail:
                parts.append(q.new_zeros(b, tail, n, d, dtype=torch.float32))
            return torch.cat(parts, 1)


class CTP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dim = cfg["dim"]
        H, W = cfg["plucker_res"]
        Ht, Wt = cfg["frame_hw"][0] // 16, cfg["frame_hw"][1] // 16
        assert (H // 4, W // 4) == (Ht, Wt), "Pluecker resolution / 4 must equal the token grid"
        self.cam_enc = CamEncoder(cfg["cam_in"], cfg["cam_hidden"], dim, (Ht, Wt), cfg["init_std"])
        self.w_add = nn.Linear(dim, dim)
        self.w_vace = nn.Linear(dim, dim)
        for lin in (self.w_add, self.w_vace):
            nn.init.normal_(lin.weight, 0.0, cfg["init_std"])
            nn.init.zeros_(lin.bias)
        self.g_add = nn.Parameter(torch.zeros(dim))
        self.g_vace = nn.Parameter(torch.zeros(dim))
        self.roce = nn.ModuleDict({str(b): RoCE(dim, cfg["heads"], cfg["head_dim"]) for b in cfg["cam_blocks"]})
        if cfg["swatch_type_emb"]:
            self.e_pal = nn.Parameter(torch.zeros(dim))
            self.e_pal_v = nn.Parameter(torch.zeros(dim))
        else:
            self.e_pal = self.e_pal_v = None


# ----------------------------------------------------------------------------------------------------------------------------- patches
def ctp_rope(x, grid_sizes, freqs, L):
    """wan_patch ms_rope_apply on the main grid (identical ops) + explicit positions for the palette tail tokens"""
    with torch.autocast("cuda", enabled=False):
        n, c = x.size(2), x.size(3) // 2
        fs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
        out = []
        for i, (f, h, w) in enumerate(grid_sizes.tolist()):
            assert f == L.n_lat and (h, w) == L.hw, (f, h, w, L.n_lat, L.hw)
            seq_len = f * h * w
            dt = 2 * fs[0].shape[1]
            inv = 1.0 / torch.pow(10000, torch.arange(0, dt, 2, dtype=torch.float64, device=x.device) / dt)
            ang = torch.outer(torch.tensor(L.t_index, dtype=torch.float64, device=x.device), inv)
            ft = torch.polar(torch.ones_like(ang), ang)
            x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2))
            freqs_i = torch.cat([ft.view(f, 1, 1, -1).expand(f, h, w, -1), fs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                                 fs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(seq_len, 1, -1)
            parts = [torch.view_as_real(x_i * freqs_i).flatten(2)]
            sh, sw = L.swatch_hw
            for (a, e, s) in L.swatch_ranges:
                ang_s = torch.outer(torch.tensor([float(L.n_ref + s)], dtype=torch.float64, device=x.device), inv)
                ft_s = torch.polar(torch.ones_like(ang_s), ang_s)
                fr = torch.cat([ft_s.view(1, 1, -1).expand(sh, sw, -1), fs[1][:sh].view(sh, 1, -1).expand(sh, sw, -1),
                                fs[2][:sw].view(1, sw, -1).expand(sh, sw, -1)], dim=-1).reshape(sh * sw, 1, -1)
                xs = torch.view_as_complex(x[i, a:e].to(torch.float64).reshape(e - a, n, -1, 2))
                parts.append(torch.view_as_real(xs * fr).flatten(2))
            last = L.swatch_ranges[-1][1] if L.swatch_ranges else seq_len
            assert last == x.shape[1], ("unexpected extra tokens", last, x.shape[1])
            out.append(torch.cat(parts))
        return torch.stack(out).float()


def ctp_self(self, x, seq_lens, grid_sizes, freqs, L):
    """global path = wan_patch ms_self grouped implementation (same q/k/v, rope, dtypes) with the ctp key rules; + RoCE residual"""
    STATS["ctp_self_calls"] += 1
    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    q = ctp_rope(self.norm_q(self.q(x)).view(b, s, n, d), grid_sizes, freqs, L)
    k = ctp_rope(self.norm_k(self.k(x)).view(b, s, n, d), grid_sizes, freqs, L)
    v = self.v(x).view(b, s, n, d)
    out_dtype = q.dtype
    groups, inv = L.attn_groups(x.device, s)
    STATS["groups"] = len(groups)
    qb, kb, vb = (t.to(torch.bfloat16) for t in (q, k, v))
    outs = []
    for qi, ki in groups:
        og = F.scaled_dot_product_attention(qb[:, qi].transpose(1, 2), kb[:, ki].transpose(1, 2), vb[:, ki].transpose(1, 2))
        outs.append(og.transpose(1, 2))
    o = torch.cat(outs, 1)[:, inv]
    cam = self.__dict__.get("_ctp_cam")
    if cam is not None and L.cam is not None:
        o = o.to(out_dtype) + cam.residual(q, k, v, L)
        return self.o(o.flatten(2))
    return self.o(o.to(out_dtype).flatten(2))


def _install_patches():
    M = MM.install()
    if getattr(M, "_ctp_patched", False):
        return M
    prev_self, prev_rope = M.WanSelfAttention.forward, M.rope_apply

    def disp_self(self, x, seq_lens, grid_sizes, freqs):
        L = MM._LAYOUT["cur"]
        if isinstance(L, CTPLayout) and type(self) is M.WanSelfAttention:
            return ctp_self(self, x, seq_lens, grid_sizes, freqs, L)
        return prev_self(self, x, seq_lens, grid_sizes, freqs)

    def disp_rope(x, grid_sizes, freqs):
        L = MM._LAYOUT["cur"]
        if isinstance(L, CTPLayout):
            return ctp_rope(x, grid_sizes, freqs, L)
        return prev_rope(x, grid_sizes, freqs)

    M.WanSelfAttention.forward = disp_self
    M.rope_apply = disp_rope
    M._ctp_patched = True
    return M


def install_ctp(model, cfg=None):
    """attach model.ctp (fp32, on the model's device) and the RoCE hooks; idempotent -> model.ctp"""
    _install_patches()
    if getattr(model, "ctp", None) is not None:
        return model.ctp
    c = dict(CTP_CFG)
    c.update(cfg or {})
    c["cam_blocks"] = [int(b) for b in c["cam_blocks"]]
    c["plucker_res"], c["frame_hw"], c["swatch_hw_tokens"] = tuple(c["plucker_res"]), tuple(c["frame_hw"]), tuple(c["swatch_hw_tokens"])
    assert c["dim"] == model.dim and c["heads"] == model.num_heads and c["head_dim"] == model.dim // model.num_heads
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(c["init_seed"]))
        mod = CTP(c)
    dev = model.patch_embedding.weight.device
    model.ctp = mod.to(dev).float()
    for p in model.ctp.parameters():
        p.requires_grad_(True)
    for b in c["cam_blocks"]:
        object.__setattr__(model.blocks[b].self_attn, "_ctp_cam", model.ctp.roce[str(b)])  # not registered twice (state lives in model.ctp)
    return model.ctp


# ----------------------------------------------------------------------------------------------------------------------------- camera
def pluecker(K, c2w, H=120, W=208, frame_hw=(480, 832)):
    """K [F,3,3] in pixels at frame_hw, c2w [F,4,4] (OpenCV) -> [F, 6, H, W] = [o x d, d], unit d, +0.5 pixel centres"""
    K, c2w = K.float(), c2w.float()
    sy, sx = frame_hw[0] / H, frame_hw[1] / W
    fx, fy, cx, cy = K[:, 0, 0] / sx, K[:, 1, 1] / sy, K[:, 0, 2] / sx, K[:, 1, 2] / sy
    u = torch.arange(W, device=K.device, dtype=torch.float32) + 0.5
    v = torch.arange(H, device=K.device, dtype=torch.float32) + 0.5
    xs = ((u[None, None, :] - cx[:, None, None]) / fx[:, None, None]).expand(-1, H, W)
    ys = ((v[None, :, None] - cy[:, None, None]) / fy[:, None, None]).expand(-1, H, W)
    d = torch.stack([xs, ys, torch.ones_like(xs)], -1)
    d = d / d.norm(dim=-1, keepdim=True)
    Rm = c2w[:, None, None, :3, :3]  # elementwise (exact fp32; the env enables TF32 matmuls)
    d = (Rm * d[..., None, :]).sum(-1)
    o = c2w[:, None, None, :3, 3].expand_as(d)
    return torch.cat([torch.linalg.cross(o, d, dim=-1), d], -1).permute(0, 3, 1, 2).contiguous()


def latent_frame_index(n_lat):
    """frame indices stacked per latent: latent 0 -> [0,0,0,0], latent j -> [4j-3 .. 4j]"""
    return [0, 0, 0, 0] + list(range(1, 4 * (n_lat - 1) + 1))


def latent_stack(p, n_lat):
    """[F, 6, H, W] (F = padded = 4 (n_lat - 1) + 1) -> [n_lat * (H/4) * (W/4), 384] in patch-embedding token order (f, h, w)"""
    Fp, C, H, W = p.shape
    assert Fp == 4 * (n_lat - 1) + 1, ("camera frames != padded frame count", Fp, n_lat)
    st = p[latent_frame_index(n_lat)].view(n_lat, 4, C, H, W).permute(0, 2, 1, 3, 4).reshape(n_lat, C * 4, H, W)  # channel = c*4 + k
    st = F.pixel_unshuffle(st, 4)  # [n_lat, 384, H/4, W/4]
    return st.permute(0, 2, 3, 1).reshape(-1, st.shape[1])


def _t(x, dev):
    return x.to(dev) if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), device=dev)


def camera_tokens(model, cam, shot_lens, dev):
    """-> (c [N_video, dim] fp32, info).  cam None (dropped) -> e_null everywhere; shot_valid False -> e_null for that shot"""
    ctp = model.ctp
    H, W = ctp.cfg["plucker_res"]
    tok = (H // 4) * (W // 4)
    outs, info = [], []
    with torch.autocast("cuda", enabled=False):
        for s, n in enumerate(shot_lens):
            cs = None if cam is None else cam[s]
            ok = cs is not None and bool(cs.get("shot_valid", True))
            if ok:
                K, c2w = _t(cs["K"], dev).float(), _t(cs["c2w"], dev).float()
                Fp = 4 * (n - 1) + 1
                if K.shape[0] < Fp:  # unpadded record: the padding frames repeat the last pose
                    K = torch.cat([K, K[-1:].expand(Fp - K.shape[0], -1, -1)])
                    c2w = torch.cat([c2w, c2w[-1:].expand(Fp - c2w.shape[0], -1, -1)])
                assert K.shape[0] == Fp, ("camera frame count", K.shape[0], Fp)
                feats = latent_stack(pluecker(K, c2w, H, W, ctp.cfg["frame_hw"]), n)
                outs.append(ctp.cam_enc(feats, n))
            else:
                outs.append(ctp.cam_enc.e_null.view(1, -1).expand(n * tok, -1))
            info.append("pluecker" if ok else ("null:dropped" if cam is None else "null:invalid"))
    return torch.cat(outs, 0), info


# ----------------------------------------------------------------------------------------------------------------------------- routing
def _route_key(rec, mode, dilate):
    """cache key of a record's routing: a record gets a private id, so two scenes never share a cached layout"""
    if "_uid" not in rec:
        rec["_uid"] = uuid.uuid4().hex
    return (rec["_uid"], mode, dilate, tuple(int(n) for n in rec["latent_lens"]), len(rec["refs"]))


def build_route(rec, mode, dilate=1):
    """(ref_access, tok_mask, info) of the record = rec['route_override'] = {ref_access, tok_mask[, info]} (made by routing.build)"""
    ro = rec.get("route_override")
    if ro is None:
        raise KeyError("the record has no 'route_override' (build it with rescene.routing.build, or call forward_ctp with route='none')")
    return ro["ref_access"], ro.get("tok_mask"), ro.get("info", {"source": "route_override"})


# ----------------------------------------------------------------------------------------------------------------------------- forward
def _inactive(rec, dev):
    """VAE latent of an all-zero video (the 'inactive' half of the VACE context), [16, >= longest shot latent length, h, w]"""
    z = rec.get("z_inactive")
    if z is None:
        raise KeyError("the record has no 'z_inactive' (VAE latent of a zero video; rescene.scene.build_record computes it)")
    return z.to(dev).float()


def make_layout(model, rec, R, shot_lens, swatch_shots, route="box", dilate=1, n_slots=None):
    cfg = model.ctp.cfg
    S = len(shot_lens)
    if n_slots is None:
        n_slots = S if cfg["reserve_swatch_slots"] else 0
    hw = (cfg["frame_hw"][0] // 16, cfg["frame_hw"][1] // 16)
    L = CTPLayout(R, shot_lens, hw, n_slots, swatch_shots, cfg["swatch_hw_tokens"])
    if route and route != "none":
        ra, tm, info = build_route(rec, route, dilate)
        L.set_route(route, ra, tm, info)
    return L


_LAYOUT_CACHE = {}


def _cached_layout(model, rec, R, shot_lens, swatch_shots, route, dilate, n_slots):
    key = (_route_key(rec, route, dilate), R, tuple(shot_lens), tuple(swatch_shots), n_slots, str(model.patch_embedding.weight.device))
    L = _LAYOUT_CACHE.get(key)
    if L is None:
        if len(_LAYOUT_CACHE) > 8:
            _LAYOUT_CACHE.clear()
        L = make_layout(model, rec, R, shot_lens, swatch_shots, route, dilate, n_slots)
        _LAYOUT_CACHE[key] = L
    L2 = copy.copy(L)  # per-forward state (contexts, camera) on a shallow copy; route and group indices shared
    L2.ctx_emb, L2.cam = None, None
    return L2


_NOISE = {}


def _fixed_noise(shape, seed, slot, dev):
    key = (tuple(shape), int(seed), int(slot), str(dev))
    if key not in _NOISE:
        if len(_NOISE) > 64:
            _NOISE.clear()
        g = torch.Generator().manual_seed(int(seed) * 100003 + int(slot))
        _NOISE[key] = torch.randn(tuple(shape), generator=g).to(dev)
    return _NOISE[key]


def forward_ctp(model, rec, xt_shots, t, contexts, cond, route="box", dilate=1, return_aux=False, context_scale=1.0):
    """-> list over shots of predictions [16, L_s, 60, 104] (fp32).  cond keys:
      z_ref  list [16,1,60,104] clean (possibly augmented) reference latents: VACE context [z;0] (mask 0) and default main prefix
      xt_ref optional list / tensor of the NOISY main-stream reference prefix (training passes (1-s) z_ref + s eps).  Absent (sampler)
             -> the same marginal at the current step: s = t / 1000, (1-s) z_ref + s eps_fixed, eps_fixed seeded by cond['prefix_seed']
             (default 0), fixed across steps
      cam    rec['cam'] or None (camera dropped -> learned null for all shots)
      z_pal  rec['z_pal'] or None (palette dropped -> no palette items; RoPE slots stay reserved)
      xt_pal optional list of NOISY palette latents for the main stream (absent -> same rule as xt_ref)
      n_swatch_slots optional override (0 reproduces wan_patch.Layout)
    return_aux -> (shots, {"ref": [16,R,60,104], "pal": list of palette predictions, "layout": CTPLayout, "swatch_shots"})"""
    ctp = model.ctp
    cfg = ctp.cfg
    dev = model.patch_embedding.weight.device
    if model.freqs.device != dev:
        model.freqs = model.freqs.to(dev)
    from wan.modules.model import sinusoidal_embedding_1d
    S = len(xt_shots)
    shot_lens = [int(x.shape[1]) for x in xt_shots]
    assert shot_lens == [int(n) for n in rec["latent_lens"]], (shot_lens, rec["latent_lens"])
    z_ref = [z.to(dev).float() for z in cond["z_ref"]]
    R = len(z_ref)
    assert R == len(rec["refs"]), (R, len(rec["refs"]))
    sig = float(t) / 1000.0
    pseed = int(cond.get("prefix_seed", 0))
    xt_ref = cond.get("xt_ref")
    if xt_ref is None:
        xt_ref = [(1 - sig) * z + sig * _fixed_noise(z.shape, pseed, i, dev) for i, z in enumerate(z_ref)]
    xt_ref = list(xt_ref.to(dev).float().split(1, 1)) if torch.is_tensor(xt_ref) else [z.to(dev).float() for z in xt_ref]
    use_pal = bool(cfg["swatch"]) and cond.get("z_pal") is not None
    swatch_shots = list(range(S)) if use_pal else []
    z_pal = [cond["z_pal"][s].to(dev).float() for s in swatch_shots]
    xt_pal = cond.get("xt_pal")
    if use_pal and xt_pal is None:
        xt_pal = [(1 - sig) * z + sig * _fixed_noise(z.shape, pseed, 1000 + s, dev) for s, z in zip(swatch_shots, z_pal)]
    else:
        xt_pal = [xt_pal[s].to(dev).float() for s in swatch_shots] if use_pal else []
    L = _cached_layout(model, rec, R, shot_lens, swatch_shots, route, dilate, cond.get("n_swatch_slots"))
    MM.embed_contexts(model, L, contexts)
    STATS["ctp_self_calls"] = STATS["cam_residual_calls"] = 0
    MM._STATS["routed_self_attn_calls"] = MM._STATS["plain_self_attn_calls"] = 0
    # camera tokens (fp32, outside autocast)
    cam_c, cam_info = camera_tokens(model, cond.get("cam"), shot_lens, dev)
    L.cam = {"tokens": cam_c, "info": cam_info}
    with torch.autocast("cuda", enabled=False):
        add_main = ctp.g_add * ctp.w_add(cam_c) if cfg["add_main"] else None
        add_vace = ctp.g_vace * ctp.w_vace(cam_c) if cfg["add_vace"] else None
    # VACE context (refs [z;0] mask 0, shots [inactive[:n]; guidance] mask 1)
    inactive = _inactive(rec, dev)
    h, w = z_ref[0].shape[-2:] if R else xt_shots[0].shape[-2:]
    ctx = [torch.cat([r, torch.zeros_like(r)], 0) for r in z_ref]
    masks = [torch.zeros(64, 1, h, w, device=dev) for _ in z_ref]
    for s, n in enumerate(shot_lens):
        zc = rec["z_ctrl"][s].to(dev).float()
        assert zc.shape[1] == n, (zc.shape, n)
        ctx.append(torch.cat([inactive[:, :n], zc], 0))
        masks.append(torch.ones(64, n, h, w, device=dev))
    vctx = torch.cat([torch.cat(ctx, 1), torch.cat(masks, 1)], 0)
    x_main = torch.cat(xt_ref + [x.to(dev).float() for x in xt_shots], 1)
    MM._LAYOUT["cur"] = L  # stays active through backward (gradient checkpointing recomputes the blocks)
    v0 = R * L.tok
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # main embeddings (VaceWanModel.forward, official order)
        x = model.patch_embedding(x_main.unsqueeze(0))
        grid_sizes = torch.stack([torch.tensor(x.shape[2:], dtype=torch.long)])
        x = x.flatten(2).transpose(1, 2)
        assert x.shape[1] == L.N
        if add_main is not None:
            x = torch.cat([x[:, :v0], (x[:, v0:] + add_main.unsqueeze(0)).to(x.dtype)], 1)
        tails = []
        for zp in xt_pal:
            u = model.patch_embedding(zp.unsqueeze(0)).flatten(2).transpose(1, 2)
            if ctp.e_pal is not None:
                u = (u + ctp.e_pal).to(x.dtype)
            tails.append(u)
        if tails:
            x = torch.cat([x] + tails, 1)
        seq_len = x.shape[1]
        assert seq_len == L.seq
        seq_lens = torch.tensor([seq_len], dtype=torch.long)
        t_tensor = torch.tensor([float(t)], device=dev)
        with amp.autocast(dtype=torch.float32):
            e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, t_tensor).float())
            e0 = model.time_projection(e).unflatten(1, (6, model.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32
        kwargs = dict(e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes, freqs=model.freqs, context=L.ctx_emb[0], context_lens=None)
        # VACE stream
        c = model.vace_patch_embedding(vctx.unsqueeze(0)).flatten(2).transpose(1, 2)
        if add_vace is not None:
            c = torch.cat([c[:, :v0], (c[:, v0:] + add_vace.unsqueeze(0)).to(c.dtype)], 1)
        ctails = []
        for zp in z_pal:
            vp = torch.cat([zp, torch.zeros_like(zp), torch.zeros(64, 1, *zp.shape[-2:], device=dev)], 0)
            u = model.vace_patch_embedding(vp.unsqueeze(0)).flatten(2).transpose(1, 2)
            if ctp.e_pal_v is not None:
                u = (u + ctp.e_pal_v).to(c.dtype)
            ctails.append(u)
        if ctails:
            c = torch.cat([c] + ctails, 1)
        assert c.shape[1] == seq_len
        new_kwargs = dict(x=x)
        new_kwargs.update(kwargs)
        hints = []
        for block in model.vace_blocks:
            c, c_skip = block(c, **new_kwargs)
            hints.append(c_skip)
        kwargs["hints"] = hints
        kwargs["context_scale"] = context_scale
        for block in model.blocks:
            x = block(x, **kwargs)
        x = model.head(x, e)
        out = model.unpatchify(x, grid_sizes)[0].float()  # main grid only (u[:prod(grid)])
        pal_pred = []
        if return_aux and L.swatch_ranges:
            g = torch.tensor([[1, *L.swatch_hw]], dtype=torch.long)
            pal_pred = [model.unpatchify(x[:, a:e_], g)[0].float() for (a, e_, s) in L.swatch_ranges]
    shots, pos = [], R
    for n in shot_lens:
        shots.append(out[:, pos:pos + n])
        pos += n
    if return_aux:
        return shots, {"ref": out[:, :R], "pal": pal_pred, "layout": L, "swatch_shots": swatch_shots}
    return shots


# ----------------------------------------------------------------------------------------------------------------------------- params / state
def _is_lora(n):
    return n.endswith(".A") or n.endswith(".B")


# ---- VACE-block self-attention q / k / v / o are trained in FULL (fp32 master weights); the main blocks and every cross-attention keep LoRA
import re as _re  # noqa: E402
_FULL_RE = _re.compile(r"^vace_blocks\.\d+\.self_attn\.(q|k|v|o)\.(weight|bias)$")


def _is_full(n):
    return bool(_FULL_RE.match(n))


class FullLinear(nn.Module):
    """trainable copy of a frozen (bf16) Linear: fp32 weight / bias, forward in the input dtype; optional LoRA merged in (W + scale B A)"""
    def __init__(self, base, A=None, B=None, scale=1.0):
        super().__init__()
        W = base.weight.detach().float().clone()
        if A is not None and B is not None:
            W = W + float(scale) * (B.detach().float().to(W.device) @ A.detach().float().to(W.device))
        self.weight = nn.Parameter(W)
        self.bias = nn.Parameter(base.bias.detach().float().clone()) if base.bias is not None else None
        self.in_features, self.out_features = base.in_features, base.out_features

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def convert_vace_sa_full(model, merge=True):
    """replace vace_blocks[*].self_attn.{q,k,v,o} (LoRALinear or Linear) by FullLinear (LoRA merged when merge=True); idempotent.
    -> number of converted modules"""
    n = 0
    for blk in model.vace_blocks:
        for name in ("q", "k", "v", "o"):
            m = getattr(blk.self_attn, name)
            if isinstance(m, FullLinear):
                continue
            if hasattr(m, "base") and hasattr(m, "A"):
                fl = FullLinear(m.base, m.A if merge else None, m.B if merge else None, m.scale)
            else:
                fl = FullLinear(m)
            setattr(blk.self_attn, name, fl.to(m.base.weight.device if hasattr(m, "base") else m.weight.device))
            n += 1
    model._ctp_vace_full = True
    return n


def ctp_state_dict(model):
    """LoRA A/B + model.ctp (+ the full VACE self-attention weights) as CPU tensors = the content of a released weight file"""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if _is_lora(k) or k.startswith("ctp.") or
            (getattr(model, "_ctp_vace_full", False) and _is_full(k))}


def load_ctp(model, sd, strict=True):
    """sd: state dict, checkpoint dict (key 'state') or path.  strict: raises on missing / unexpected keys or shape mismatch."""
    if isinstance(sd, str):
        sd = torch.load(sd, map_location="cpu", weights_only=False)
    if "state" in sd and isinstance(sd["state"], dict):
        sd = sd["state"]
    if any(_is_full(k) for k in sd) and not getattr(model, "_ctp_vace_full", False):
        convert_vace_sa_full(model, merge=False)  # VACE self-attention weights are stored in full, their LoRA does not exist
    full = getattr(model, "_ctp_vace_full", False)
    own = {k: v for k, v in model.state_dict().items() if _is_lora(k) or k.startswith("ctp.") or (full and _is_full(k))}
    missing = sorted(set(own) - set(sd))
    unexpected = sorted(set(sd) - set(own))
    bad = sorted(k for k in set(own) & set(sd) if tuple(own[k].shape) != tuple(sd[k].shape))
    if strict and (missing or unexpected or bad):
        raise RuntimeError(f"load_ctp strict: missing {len(missing)} {missing[:5]} unexpected {len(unexpected)} {unexpected[:5]} shape {bad[:5]}")
    with torch.no_grad():
        for k, v in sd.items():
            if k in own and k not in bad:
                own[k].copy_(v.to(own[k].dtype))
    return {"loaded": len(set(own) & set(sd)) - len(bad), "missing": missing, "unexpected": unexpected, "shape_mismatch": bad}


def ctp_zero_(model):
    """official-model baseline: LoRA B, every gate and the swatch type embeddings to zero (the camera branch is then an exact no-op)"""
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(".B") or n.split(".")[-1] in ("g_add", "g_vace", "g_cam", "e_pal", "e_pal_v"):
                p.zero_()


def gate_norms(model):
    ctp = model.ctp
    d = {"g_add": float(ctp.g_add.norm()), "g_vace": float(ctp.g_vace.norm())}
    gc = [float(ctp.roce[k].g_cam.norm()) for k in ctp.roce]
    if gc:
        d.update(g_cam_mean=float(np.mean(gc)), g_cam_max=float(np.max(gc)), g_cam=gc)
    if ctp.e_pal is not None:
        d.update(e_pal=float(ctp.e_pal.norm()), e_pal_v=float(ctp.e_pal_v.norm()))
    return d
