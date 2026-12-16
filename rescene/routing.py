"""Reference routing: which reference image a video token may attend to in self-attention.

Background reference of shot s -> all tokens of shot s, no token of another shot.
Actor reference                -> the tokens covered by that actor's boxes (16 x 16 pixel patches touched by a visible box pixel in any
                                  frame of the token's latent, grown by one patch), in the shots that list the actor."""
import numpy as np
import torch


def token_masks(aid_map, actor_ids, n_lat, hw_tokens, dilate=1):
    """aid_map int [F, H, W] (actor index of the front-most box pixel, -1 = none; F = real frames of the shot, without padding)
    -> bool [n_lat * Hs * Ws, len(actor_ids)]: token (latent, row, col) x actor"""
    F, H, W = aid_map.shape
    Hs, Ws = hw_tokens
    ph, pw = H // Hs, W // Ws
    assert ph * Hs == H and pw * Ws == W, (aid_map.shape, hw_tokens)
    out = torch.zeros(n_lat * Hs * Ws, len(actor_ids), dtype=torch.bool)
    for li in range(n_lat):
        frames = [0] if li == 0 else list(range(4 * li - 3, min(4 * li + 1, F)))  # latent 0 = frame 0, latent j = frames 4j-3 .. 4j
        for j, aid in enumerate(actor_ids):
            occ = np.zeros((H, W), bool)
            for fr in frames:
                occ |= aid_map[fr] == aid
            blk = occ.reshape(Hs, ph, Ws, pw).any(axis=(1, 3))
            if dilate:
                pad = np.pad(blk, dilate)
                grown = np.zeros_like(blk)
                for dy in range(2 * dilate + 1):
                    for dx in range(2 * dilate + 1):
                        grown |= pad[dy:dy + Hs, dx:dx + Ws]
                blk = grown
            out[li * Hs * Ws:(li + 1) * Hs * Ws, j] = torch.from_numpy(blk.reshape(-1))
    return out


def build(refs, latent_lens, aid_maps, present, actor_index, hw_tokens, dilate=1):
    """refs        list of {"kind": "actor" | "background", "actor": letter or None, "shot": index or None}
    latent_lens    latent length per shot
    aid_maps       per shot int [F, H, W]
    present        per shot the set of actor letters listed in the shot
    actor_index    {letter: index used in aid_maps}
    -> {"ref_access": per shot the list of reference indices, "tok_mask": bool [sum(latent_lens) * Hs * Ws, n_ref], "info"}"""
    tok = hw_tokens[0] * hw_tokens[1]
    ref_access, rows, cover = [], [], []
    for si, n in enumerate(latent_lens):
        acc = [r for r, ref in enumerate(refs)
               if (ref["kind"] == "actor" and ref["actor"] in present[si]) or (ref["kind"] == "background" and ref["shot"] == si)]
        ref_access.append(acc)
        row = torch.zeros(n * tok, len(refs), dtype=torch.bool)
        act = [r for r in acc if refs[r]["kind"] == "actor"]
        if act:
            tm = token_masks(aid_maps[si], [actor_index[refs[r]["actor"]] for r in act], n, hw_tokens, dilate)
            for j, r in enumerate(act):
                row[:, r] = tm[:, j]
                cover.append({"shot": si, "actor": refs[r]["actor"], "token_share": round(float(tm[:, j].float().mean()), 4)})
        for r in acc:
            if refs[r]["kind"] == "background":
                row[:, r] = True
        rows.append(row)
    return {"ref_access": ref_access, "tok_mask": torch.cat(rows, 0), "info": {"source": "boxes", "dilate": dilate, "cover": cover}}
