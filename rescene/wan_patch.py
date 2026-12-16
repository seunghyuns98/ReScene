"""Joint multi-shot path on the official Wan2.1-VACE code.

The Wan2.1 repository is used unchanged on disk and is patched at import time.  Mechanisms:
  * shot-wise VAE encode / decode: each shot is encoded on its own (latent length 1 + (F - 1) / 4); the latents are concatenated on
    the latent time axis AFTER the VACE reference prefix:  [R reference frames][shot 0: n0][shot 1: n1] ...
  * cross-shot information sharing: full self-attention over the whole token sequence.
  * shot-aware positional encoding ('narrative RoPE'): temporal RoPE index = latent frame position + PHASE * shot_id (PHASE 0.5, the
    shot phase shift of MultiShotMaster); reference frames keep 0 .. R-1; computed at fractional positions from the same theta as
    Wan's rope_params.
  * per-shot text: tokens of shot i cross-attend ONLY to caption i (umT5); the reference prefix tokens attend to caption 0.
    Applies to the main blocks AND the VACE blocks (same class).
  * VACE context: per shot [VAE(zero video of that shot's length) ; VAE(guidance video)] + 64 mask channels (= 1), references
    [VAE(reference) ; 0] with mask 0, concatenated in the same order as the latents.
  * reference routing in self-attention: a video token may attend only to the reference frames it is allowed to see (model.py).
LoRA: rank r on q / k / v / o of self- and cross-attention of every main block and every VACE block (B zero-init).
Everything else (patch embeddings, FFN, norms, modulation, VACE projections, head, VAE, T5) stays frozen."""
import contextlib
import os
import sys

import torch
import torch.nn.functional as F

from .lora import LoRALinear

PHASE = 0.5
_LAYOUT = {"cur": None}
_ORIG = {}
_STATS = {"routed_self_attn_calls": 0, "plain_self_attn_calls": 0, "mask_shape": None, "mask_device": None, "impl": None}
ROUTE_IMPL = os.environ.get("RESCENE_ROUTE_IMPL", "grouped")  # grouped (exact, fast backends) | dense (boolean mask, reference implementation)

# Wan2.1's default negative prompt
NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
       "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def sdpa_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None, q_scale=None, causal=False,
                   window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16, version=None):
    """drop-in for wan.modules.attention.flash_attention built on torch SDPA (no flash-attn package needed)"""
    out_dtype = q.dtype
    q, k, v = (x.to(dtype).transpose(1, 2) for x in (q, k, v))  # [B, heads, L, dim]
    if q_scale is not None:
        q = q * q_scale
    mask = None
    if k_lens is not None and int(k_lens.min()) < k.shape[2]:
        ar = torch.arange(k.shape[2], device=k.device)[None, :]
        mask = (ar < k_lens.to(k.device)[:, None])[:, None, None, :]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale)
    return o.transpose(1, 2).to(out_dtype)


def import_wan(wan_repo=None):
    """make the official Wan2.1 repository importable (argument, or environment variable WAN_REPO) and route its attention through SDPA"""
    repo = wan_repo or os.environ.get("WAN_REPO")
    if repo:
        repo = os.path.abspath(os.path.expanduser(repo))
        if not os.path.isdir(os.path.join(repo, "wan")):
            raise FileNotFoundError(f"no 'wan' package inside {repo}: pass the root of a clone of https://github.com/Wan-Video/Wan2.1")
        if repo not in sys.path:
            sys.path.insert(0, repo)
    try:
        import wan.modules.attention as A
        import wan.modules.model as M
    except ImportError as e:
        raise ImportError("cannot import the Wan2.1 code: clone https://github.com/Wan-Video/Wan2.1, install its requirements, and pass "
                          "--wan_repo <path> (or set WAN_REPO)") from e
    A.flash_attention = sdpa_attention
    M.flash_attention = sdpa_attention
    return M


class Layout:
    """token layout of ONE sample: R refs, shot latent lengths, TOKEN grid (h, w) = latent grid / patch (2, 2); contexts set per forward"""
    def __init__(self, n_ref, shot_lens, hw):
        self.n_ref, self.shot_lens, self.hw = int(n_ref), [int(n) for n in shot_lens], (int(hw[0]), int(hw[1]))
        tok = self.hw[0] * self.hw[1]
        self.t_index = [float(i) for i in range(self.n_ref)]
        self.ranges = [(0, self.n_ref * tok, 0)] if self.n_ref else []
        pos = self.n_ref
        for si, n in enumerate(self.shot_lens):
            self.t_index += [pos + k + PHASE * si for k in range(n)]
            self.ranges.append((pos * tok, (pos + n) * tok, si))
            pos += n
        self.n_lat = pos
        self.ctx_emb = None  # list of [1, 512, dim] after model.text_embedding, one per shot
        self.route = None  # None (every token attends to every reference) | dict from set_route()
        self._mask_cache = {}

    def set_route(self, mode, ref_access, tok_mask=None, info=None):
        """reference routing in SELF-attention (main blocks and VACE blocks):
        mode 'shot': shot-i tokens may attend to the reference frames listed in ref_access[i] only (shot-wise routing);
        mode 'box' : additionally the ACTOR reference r is visible only to the shot tokens flagged in tok_mask[token, r]
                     (tok_mask: bool [sum(shot_lens) * tok, n_ref], CPU; background references stay shot-wise).
        Reference tokens themselves and shot <-> shot attention are unchanged (cross-shot self-attention is kept)."""
        self.route = {"mode": mode, "ref_access": [sorted(int(r) for r in s) for s in ref_access], "tok_mask": tok_mask, "info": info or {}}
        self._mask_cache = {}

    def attn_mask(self, device, seq):
        """bool [1, 1, seq, seq] (True = may attend); built once per device; seq >= n_lat * tok (padding tokens attend to everything)"""
        if self.route is None:
            return None
        key = (str(device), int(seq))
        if key in self._mask_cache:
            return self._mask_cache[key]
        tok = self.hw[0] * self.hw[1]
        N, R = self.n_lat * tok, self.n_ref
        m = torch.ones(seq, seq, dtype=torch.bool)
        if R:
            allow = torch.zeros(N - R * tok, R, dtype=torch.bool)  # shot token x reference frame
            pos = 0
            for si, n in enumerate(self.shot_lens):
                allow[pos:pos + n * tok, self.route["ref_access"][si]] = True
                pos += n * tok
            if self.route["mode"] == "box" and self.route["tok_mask"] is not None:
                tm = self.route["tok_mask"].bool()
                assert tm.shape == allow.shape, (tm.shape, allow.shape)
                allow &= tm
            m[R * tok:N, :R * tok] = allow.repeat_interleave(tok, dim=1)
        m = m.to(device)[None, None]
        self._mask_cache[key] = m
        return m

    def attn_groups(self, device, seq):
        """routing as a partition of the query tokens: reference tokens (all keys) + per shot, groups of video tokens with the same set of
        allowed reference frames -> (q_idx, k_idx) pairs; attention inside a group needs no mask (exactly the dense-mask result)"""
        if self.route is None:
            return None
        key = ("groups", str(device), int(seq))
        if key in self._mask_cache:
            return self._mask_cache[key]
        tok = self.hw[0] * self.hw[1]
        N, R = self.n_lat * tok, self.n_ref
        allk = torch.arange(seq)
        video_k = torch.arange(R * tok, seq)  # video keys (+ padding keys, allowed for everyone as in the dense mask)
        groups = []
        if R:
            groups.append((torch.arange(0, R * tok), allk))
        allow = torch.zeros(N - R * tok, R, dtype=torch.bool)
        pos = 0
        for si, n in enumerate(self.shot_lens):
            allow[pos:pos + n * tok, self.route["ref_access"][si]] = True
            pos += n * tok
        if self.route["mode"] == "box" and self.route["tok_mask"] is not None:
            allow &= self.route["tok_mask"].bool()
        if R:
            codes = (allow.long() * (2 ** torch.arange(R))).sum(1)
            for c in torch.unique(codes).tolist():
                qi = torch.nonzero(codes == c).flatten() + R * tok
                refs = [r for r in range(R) if (c >> r) & 1]
                rk = torch.cat([torch.arange(r * tok, (r + 1) * tok) for r in refs]) if refs else torch.zeros(0, dtype=torch.long)
                groups.append((qi, torch.cat([rk, video_k])))
        else:
            groups.append((torch.arange(0, N), allk))
        if seq > N:  # padding queries: all keys (dense-mask semantics)
            groups.append((torch.arange(N, seq), allk))
        perm = torch.cat([g[0] for g in groups])
        assert perm.numel() == seq and torch.equal(torch.sort(perm).values, torch.arange(seq)), "groups must partition the queries"
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(seq)
        out = ([(g[0].to(device), g[1].to(device)) for g in groups], inv.to(device))
        self._mask_cache[key] = out
        return out

    def shot_frame_slices(self):
        out, pos = [], self.n_ref
        for n in self.shot_lens:
            out.append(slice(pos, pos + n))
            pos += n
        return out

    def describe(self):
        d = {"n_ref": self.n_ref, "shot_latent_lens": self.shot_lens, "hw": self.hw, "t_index": self.t_index, "token_ranges_ctx": self.ranges, "phase": PHASE}
        if self.route is not None:
            d["route"] = {"mode": self.route["mode"], "ref_access_per_shot": self.route["ref_access"], "info": self.route["info"],
                          "tok_mask_true_frac_per_ref": [round(float(x), 4) for x in self.route["tok_mask"].float().mean(0)] if self.route.get("tok_mask") is not None else None}
        else:
            d["route"] = None
        return d


@contextlib.contextmanager
def active(layout):
    prev = _LAYOUT["cur"]
    _LAYOUT["cur"] = layout
    try:
        yield
    finally:
        _LAYOUT["cur"] = prev


def install(wan_repo=None):
    """monkeypatch rope_apply, WanT2VCrossAttention.forward and WanSelfAttention.forward (effective only while a Layout is active)"""
    M = import_wan(wan_repo)
    if getattr(M, "_ms_patched", False):
        return M
    orig_rope, orig_cross, orig_self = M.rope_apply, M.WanT2VCrossAttention.forward, M.WanSelfAttention.forward
    _ORIG.update(rope=orig_rope, cross=orig_cross, self=orig_self)

    def ms_self(self, x, seq_lens, grid_sizes, freqs):
        """original forward unless a Layout with a route is active; then SDPA with the routing mask (same q/k/v, rope, dtypes)"""
        L = _LAYOUT["cur"]
        if L is None or L.route is None or type(self) is not M.WanSelfAttention:
            _STATS["plain_self_attn_calls"] += 1
            return orig_self(self, x, seq_lens, grid_sizes, freqs)
        _STATS["routed_self_attn_calls"] += 1
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = M.rope_apply(self.norm_q(self.q(x)).view(b, s, n, d), grid_sizes, freqs)
        k = M.rope_apply(self.norm_k(self.k(x)).view(b, s, n, d), grid_sizes, freqs)
        v = self.v(x).view(b, s, n, d)
        out_dtype = q.dtype
        if ROUTE_IMPL == "grouped" and (seq_lens is None or int(seq_lens.min()) >= s):
            # exact grouped form of the routing mask: queries with the same allowed reference frames attend, without a mask, to exactly
            # those keys (fast SDPA backends stay available); outputs re-assembled in token order
            groups, inv = L.attn_groups(x.device, s)
            _STATS["mask_shape"], _STATS["mask_device"], _STATS["impl"] = ("grouped", len(groups)), str(x.device), "grouped"
            qb, kb, vb = (t.to(torch.bfloat16) for t in (q, k, v))
            outs = []
            for qi, ki in groups:
                og = F.scaled_dot_product_attention(qb[:, qi].transpose(1, 2), kb[:, ki].transpose(1, 2), vb[:, ki].transpose(1, 2))
                outs.append(og.transpose(1, 2))
            o = torch.cat(outs, 1)[:, inv]
            return self.o(o.to(out_dtype).flatten(2))
        mask = L.attn_mask(x.device, s)
        _STATS["mask_shape"], _STATS["mask_device"], _STATS["impl"] = tuple(mask.shape), str(mask.device), "dense"
        if seq_lens is not None and int(seq_lens.min()) < s:  # key padding
            ar = torch.arange(s, device=x.device)[None, :]
            mask = mask & (ar < seq_lens.to(x.device)[:, None])[:, None, None, :]
        qb, kb, vb = (t.to(torch.bfloat16).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mask)
        return self.o(o.transpose(1, 2).to(out_dtype).flatten(2))

    @torch.amp.autocast("cuda", enabled=False)
    def ms_rope_apply(x, grid_sizes, freqs):
        L = _LAYOUT["cur"]
        if L is None:
            return orig_rope(x, grid_sizes, freqs)
        n, c = x.size(2), x.size(3) // 2
        fs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
        out = []
        for i, (f, h, w) in enumerate(grid_sizes.tolist()):
            assert f == L.n_lat and (h, w) == L.hw, (f, h, w, L.n_lat, L.hw)
            seq_len = f * h * w
            dt = 2 * fs[0].shape[1]
            inv = 1.0 / torch.pow(10000, torch.arange(0, dt, 2, dtype=torch.float64, device=x.device) / dt)
            ang = torch.outer(torch.tensor(L.t_index, dtype=torch.float64, device=x.device), inv)
            ft = torch.polar(torch.ones_like(ang), ang)  # [f, dt/2]; integer indices reproduce rope_params exactly
            x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2))
            freqs_i = torch.cat([ft.view(f, 1, 1, -1).expand(f, h, w, -1), fs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                                 fs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(seq_len, 1, -1)
            x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
            out.append(torch.cat([x_i, x[i, seq_len:]]))
        return torch.stack(out).float()

    def ms_cross(self, x, context, context_lens):
        L = _LAYOUT["cur"]
        if L is None or L.ctx_emb is None:
            return orig_cross(self, x, context, context_lens)
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        kv, outs = {}, []
        for (s, e, ci) in L.ranges:
            if ci not in kv:
                c = L.ctx_emb[ci].to(x.dtype)
                if c.shape[0] != b:
                    c = c.expand(b, -1, -1)
                kv[ci] = (self.norm_k(self.k(c)).view(b, -1, n, d), self.v(c).view(b, -1, n, d))
            k, v = kv[ci]
            outs.append(M.flash_attention(q[:, s:e], k, v, k_lens=None))
        last = L.ranges[-1][1]
        if q.shape[1] > last:  # seq_len padding tokens -> context 0
            k, v = kv[L.ranges[0][2]]
            outs.append(M.flash_attention(q[:, last:], k, v, k_lens=None))
        return self.o(torch.cat(outs, 1).flatten(2))

    M.rope_apply = ms_rope_apply
    M.WanT2VCrossAttention.forward = ms_cross
    M.WanSelfAttention.forward = ms_self
    M._ms_patched = True
    return M


def add_lora(model, lora_rank=32):
    """wrap q / k / v / o of self- and cross-attention of every main block and every VACE block -> list of LoRA parameters (fp32)"""
    params = []
    for blocks in (model.blocks, model.vace_blocks):
        for blk in blocks:
            for attn in (blk.self_attn, blk.cross_attn):
                for name in ("q", "k", "v", "o"):
                    lin = LoRALinear(getattr(attn, name), lora_rank, float(lora_rank))
                    lin.A.data = lin.A.data.float()
                    lin.B.data = lin.B.data.float()
                    setattr(attn, name, lin)
                    params += [lin.A, lin.B]
    return params


def load_model(base_dir, device, lora_rank=32, grad_ckpt=False, dtype=torch.bfloat16, wan_repo=None):
    """VaceWanModel from the Wan2.1-VACE weight folder (frozen, bf16 weights) + LoRA (fp32 params) -> (model, lora_params, info)"""
    install(wan_repo)
    from wan.modules.vace_model import VaceWanModel
    model = VaceWanModel.from_pretrained(base_dir, torch_dtype=dtype)
    model.requires_grad_(False)
    params = add_lora(model, lora_rank) if lora_rank else []
    model.to(device)
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    if grad_ckpt:  # training only
        for blk in list(model.blocks) + list(model.vace_blocks):
            f = blk.forward

            def g(*a, _f=f, **k):
                return torch.utils.checkpoint.checkpoint(_f, *a, use_reentrant=False, **k)
            blk.forward = g
    info = {"dim": model.dim, "num_layers": model.num_layers, "num_heads": model.num_heads, "vace_layers": list(model.vace_layers), "lora_rank": lora_rank,
            "lora_modules": "blocks[*].{self_attn,cross_attn}.{q,k,v,o} + vace_blocks[*].{self_attn,cross_attn}.{q,k,v,o}",
            "n_lora_modules": (len(model.blocks) + len(model.vace_blocks)) * 8 if lora_rank else 0,
            "params_total": sum(p.numel() for p in model.parameters()), "params_lora": sum(p.numel() for p in params), "weight_dtype": str(dtype)}
    return model, params, info


def embed_contexts(model, layout, contexts):
    """contexts: list of raw umT5 embeddings [L, 4096] (one per shot) -> layout.ctx_emb through the frozen text_embedding MLP"""
    with torch.no_grad():
        embs = []
        for u in contexts:
            u = u.to(next(model.parameters()).device)
            pad = torch.cat([u, u.new_zeros(model.text_len - u.size(0), u.size(1))])[None]
            embs.append(model.text_embedding(pad.to(model.text_embedding[0].weight.dtype)))
    layout.ctx_emb = embs
