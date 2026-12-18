#!/usr/bin/env python3
"""NemoChonk (Mistral 5) vision tower in PyTorch.

Loads the pixtral-style clip weights from the ggml-org mmproj GGUF
(mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf) and turns an image into
text-model embeddings (projection_dim = 3072, BF16).

Reference: llama.cpp tools/mtmd/models/pixtral.cpp + mtmd-graph.cpp (build_vit,
build_rope_2d) + mtmd-image.cpp (longest_edge preprocessor).

Output file format (little-endian):
    magic  "SVE1" (0x31455653) uint32
    n_tokens uint32, n_x uint32, n_y uint32 (px, py after merge), n_embd uint32
    then n_tokens * n_embd float32 rows (vision embeddings, BF16 values widened)
"""
import argparse
import math
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# --------------------------------------------------------------------------
# GGUF reader (only what mmproj needs: F32 / BF16 / F16 tensors)
# --------------------------------------------------------------------------
class GGUF:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self._read_header()

    def _rd(self, fmt):
        sz = struct.calcsize(fmt)
        d = self.f.read(sz)
        return struct.unpack(fmt, d)[0]

    def _rstr(self):
        n = self._rd("<Q")
        return self.f.read(n).decode("utf-8")

    def _rval(self, t):
        if t == 8:
            return self._rstr()
        if t == 9:
            et = self._rd("<I")
            n = self._rd("<Q")
            return [self._rval(et) for _ in range(n)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
               7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
        return self._rd(fmt)

    def _read_header(self):
        f = self.f
        magic = f.read(4)
        assert magic == b"GGUF", magic
        self.version = self._rd("<I")
        self.n_tensors = self._rd("<Q")
        self.n_kv = self._rd("<Q")
        kv = {}
        for _ in range(self.n_kv):
            k = self._rstr()
            t = self._rd("<I")
            kv[k] = self._rval(t)
        self.kv = kv
        self.tensors = {}
        for _ in range(self.n_tensors):
            name = self._rstr()
            nd = self._rd("<I")
            dims = [self._rd("<Q") for _ in range(nd)]
            tt = self._rd("<I")
            off = self._rd("<Q")
            self.tensors[name] = (dims, tt, off)
        alignment = int(kv.get("general.alignment", 32))
        pos = f.tell()
        self.data_offset = (pos + alignment - 1) // alignment * alignment

    def get(self, name, dtype=torch.float32, device="cpu"):
        dims, tt, off = self.tensors[name]
        if tt == 0:
            np_dt, tsz = np.float32, 4
        elif tt == 30:
            np_dt, tsz = np.uint16, 2
        elif tt == 1:
            np_dt, tsz = np.float16, 2
        else:
            raise RuntimeError("unsupported ggml type %d for %s" % (tt, name))
        n = int(np.prod(dims)) if dims else 1
        self.f.seek(self.data_offset + off)
        raw = self.f.read(n * tsz)
        arr = np.frombuffer(raw, dtype=np_dt)
        shape = tuple(reversed(dims))
        if tt == 30:
            t = torch.from_numpy(arr.copy()).view(torch.bfloat16).reshape(shape)
        elif tt == 0:
            t = torch.from_numpy(arr.copy()).float().reshape(shape)
        else:
            t = torch.from_numpy(arr.copy()).float().reshape(shape)
        return t.to(dtype=dtype, device=device)


# --------------------------------------------------------------------------
# preprocessing (llama.cpp mtmd_image_preprocessor_longest_edge + calc_size_preserved_ratio)
# --------------------------------------------------------------------------
PATCH = 14
MERGE = 2
LONGEST_EDGE = 1540
MEAN = (0.48145467042922974, 0.45782750844955444, 0.40821072459220886)
STD = (0.2686295509338379, 0.2613025903701782, 0.27577710151672363)


def target_size(w, h, patch=PATCH, merge=MERGE, longest_edge=LONGEST_EDGE):
    align = patch * merge
    # step 1: scale down if longer edge exceeds longest_edge (round half even)
    ratio = max(w, h) / float(longest_edge)
    if ratio > 1.0:
        w = max(1, int(round(w / ratio)))
        h = max(1, int(round(h / ratio)))
    # step 2: calc_size_preserved_ratio
    n_tokens_side = (longest_edge + align - 1) // align
    max_pixels = n_tokens_side * n_tokens_side * patch * patch * merge * merge
    edge = min(longest_edge, max(w, h))
    scale = min(edge / w, edge / h)
    wb = int(math.ceil(w * scale / align)) * align
    hb = int(math.ceil(h * scale / align)) * align
    if wb * hb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(align, int(math.floor(h / beta / align)) * align)
        wb = max(align, int(math.floor(w / beta / align)) * align)
    if wb * hb > max_pixels:
        if wb > hb:
            wb = max(align, max_pixels // hb // align * align)
        else:
            hb = max(align, max_pixels // wb // align * align)
    return wb, hb


def preprocess(img: Image.Image):
    w, h = img.size
    tw, th = target_size(w, h)
    img = img.convert("RGB").resize((tw, th), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)
    x = (x - mean) / std
    return x, tw, th


# --------------------------------------------------------------------------
# vision tower
# --------------------------------------------------------------------------
def rmsnorm(x, w, eps=1e-5):
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * w.float()).to(x.dtype)


def rope2d(x, pos_h, pos_w, theta=10000.0, n_head_dim=128):
    """ggml build_rope_2d: adjacent-pair rotation, first 64 dims pos_h, second 64 pos_w."""
    n, heads, d = x.shape
    half = d // 2  # 64
    npairs = half // 2  # 32
    dev = x.device
    j = torch.arange(npairs, device=dev, dtype=torch.float32)
    # freq for first half: theta^(-2j/n_dims) with n_dims=half
    freq = theta ** (-2.0 * j / half)
    ang_h = pos_h.float().unsqueeze(1) * freq.unsqueeze(0)  # [n, 32]
    freq_scale = theta ** (-2.0 / d)
    ang_w = pos_w.float().unsqueeze(1) * (freq * freq_scale).unsqueeze(0)  # [n, 32]

    out = x.clone()
    # first half dims [0, half): pairs (2j, 2j+1)
    idx = torch.arange(npairs, device=dev) * 2
    c, s = torch.cos(ang_h).to(x.dtype), torch.sin(ang_h).to(x.dtype)
    x0 = out[:, :, idx]
    x1 = out[:, :, idx + 1]
    out[:, :, idx] = x0 * c.unsqueeze(1) - x1 * s.unsqueeze(1)
    out[:, :, idx + 1] = x0 * s.unsqueeze(1) + x1 * c.unsqueeze(1)
    # second half dims [half, d): pairs (half+2j, half+2j+1)
    c, s = torch.cos(ang_w).to(x.dtype), torch.sin(ang_w).to(x.dtype)
    x0 = out[:, :, half + idx]
    x1 = out[:, :, half + idx + 1]
    out[:, :, half + idx] = x0 * c.unsqueeze(1) - x1 * s.unsqueeze(1)
    out[:, :, half + idx + 1] = x0 * s.unsqueeze(1) + x1 * c.unsqueeze(1)
    return out


def sdpa_lowmem(q, k, v):
    """Memory-safe scaled dot product attention (fp32 chunked over query rows).

    On Volta the bf16 math fallback of F.scaled_dot_product_attention materialises the
    full n*n attention matrix (several GB for a ~74x74 patch grid = 1024px images) and the
    memory-efficient kernel does not accept bf16.  Computing the attention in fp32 for
    chunks of query rows matches the math path's precision with a bounded (~0.6 GiB)
    scratch footprint, so the encoder can run alongside the resident 6-GPU engine.
    """
    if not q.is_cuda or q.shape[2] <= 1024:
        return F.scaled_dot_product_attention(q, k, v)
    CH = 256
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(q.shape[3])
    kf = k[0].float()                         # [H, N, D]
    vf = v[0].float()                         # [H, N, D]
    kft = kf.transpose(1, 2)                  # [H, D, N]
    N = q.shape[2]
    for i in range(0, N, CH):
        qi = q[0][:, i:i + CH].float()        # [H, c, D]
        s = torch.bmm(qi, kft) * scale        # [H, c, N]
        p = torch.softmax(s, dim=-1)
        o = torch.bmm(p, vf)                  # [H, c, D]
        out[0][:, i:i + CH] = o.to(q.dtype)
    return out


class VisionTower:
    def __init__(self, gguf_path, device="cuda", dtype=torch.bfloat16):
        self.device = device
        self.dtype = dtype
        g = GGUF(gguf_path)
        kv = g.kv
        self.hidden = int(kv["clip.vision.embedding_length"])
        self.n_layer = int(kv["clip.vision.block_count"])
        self.n_heads = int(kv["clip.vision.attention.head_count"])
        self.head_dim = self.hidden // self.n_heads
        self.proj_dim = int(kv["clip.vision.projection_dim"])
        self.eps = float(kv["clip.vision.attention.layer_norm_epsilon"])
        self.rope_theta = float(kv["clip.rope.freq_base"])
        self.kv = kv

        self.patch_conv = g.get("v.patch_embd.weight", dtype, device)
        self.pre_ln = g.get("v.pre_ln.weight", torch.float32, device)
        self.blocks = []
        for i in range(self.n_layer):
            p = "v.blk.%d." % i
            self.blocks.append(dict(
                ln1=g.get(p + "ln1.weight", torch.float32, device),
                ln2=g.get(p + "ln2.weight", torch.float32, device),
                q=g.get(p + "attn_q.weight", dtype, device),
                k=g.get(p + "attn_k.weight", dtype, device),
                v=g.get(p + "attn_v.weight", dtype, device),
                o=g.get(p + "attn_out.weight", dtype, device),
                gate=g.get(p + "ffn_gate.weight", dtype, device),
                up=g.get(p + "ffn_up.weight", dtype, device),
                down=g.get(p + "ffn_down.weight", dtype, device),
            ))
        self.input_norm = g.get("mm.input_norm.weight", torch.float32, device)
        self.merger = g.get("mm.patch_merger.weight", dtype, device)   # [hidden, hidden*4]
        self.mm1 = g.get("mm.1.weight", dtype, device)                 # [proj_dim, hidden]
        self.mm2 = g.get("mm.2.weight", dtype, device)                 # [proj_dim, proj_dim]
        self.img_break = g.get("v.token_embd.img_break", torch.float32, device)  # [proj_dim]

    @torch.no_grad()
    def forward(self, pixel):
        """pixel: [3,H,W] float32 normalized -> [n_tokens, proj_dim] float32"""
        dtype = self.dtype
        x = pixel.unsqueeze(0).to(self.device, dtype=dtype)
        feats = F.conv2d(x, self.patch_conv.to(dtype), stride=PATCH)  # [1, hidden, ny, nx]
        _, _, ny, nx = feats.shape
        n = ny * nx
        cur = feats[0].flatten(1).t().contiguous()  # [ny*nx, hidden], x fastest
        ys = torch.arange(ny, device=self.device)
        xs = torch.arange(nx, device=self.device)
        pos_h = ys.unsqueeze(1).expand(ny, nx).reshape(-1).float()
        pos_w = xs.unsqueeze(0).expand(ny, nx).reshape(-1).float()

        cur = rmsnorm(cur, self.pre_ln, self.eps)
        for blk in self.blocks:
            h = rmsnorm(cur, blk["ln1"], self.eps)
            q = F.linear(h, blk["q"]).view(n, self.n_heads, self.head_dim)
            k = F.linear(h, blk["k"]).view(n, self.n_heads, self.head_dim)
            v = F.linear(h, blk["v"]).view(n, self.n_heads, self.head_dim)
            q = rope2d(q, pos_h, pos_w, self.rope_theta, self.head_dim)
            k = rope2d(k, pos_h, pos_w, self.rope_theta, self.head_dim)
            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)
            o = sdpa_lowmem(q, k, v)
            o = o[0].transpose(0, 1).reshape(n, self.hidden)
            o = F.linear(o, blk["o"])
            cur = cur + o
            h = rmsnorm(cur, blk["ln2"], self.eps)
            h = F.silu(F.linear(h, blk["gate"])) * F.linear(h, blk["up"])
            cur = cur + F.linear(h, blk["down"])

        cur = rmsnorm(cur, self.input_norm, self.eps)
        # [ny, nx, hidden] -> [hidden, ny, nx]
        cur = cur.view(ny, nx, self.hidden).permute(2, 0, 1).unsqueeze(0).float()
        u = F.unfold(cur, kernel_size=2, stride=2)[0].t()  # [L, hidden*4]
        u = F.linear(u, self.merger.float())
        u = F.gelu(F.linear(u, self.mm1.float()), approximate="tanh")
        u = F.linear(u, self.mm2.float())  # [L, proj_dim]
        px, py = nx // 2, ny // 2
        assert u.shape[0] == px * py, (u.shape, px, py)
        u = u.view(py, px, self.proj_dim)
        pieces = []
        brk = self.img_break.float().view(1, self.proj_dim)
        for r in range(py):
            pieces.append(u[r])
            if r < py - 1:
                pieces.append(brk)
        out = torch.cat(pieces, dim=0)
        return out, px, py, nx, ny


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--max-edge", type=int, default=0, help="debug: cap image longest edge")
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    img = Image.open(args.image).convert("RGB")
    if args.max_edge > 0:
        w, h = img.size
        s = args.max_edge / max(w, h)
        if s < 1:
            img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)

    pix, tw, th = preprocess(img)
    tower = VisionTower(args.mmproj, device=args.device, dtype=dtype)
    out, px, py, nx, ny = tower.forward(pix)
    emb = out.float().cpu().numpy()
    with open(args.out, "wb") as f:
        f.write(struct.pack("<IIIII", 0x31455653, emb.shape[0], px, py, emb.shape[1]))
        f.write(emb.astype(np.float32).tobytes())
    print("image %dx%d -> %dx%d (patch grid %dx%d) -> %d tokens x %d  mean=%.4f std=%.4f" % (
        img.size[0], img.size[1], tw, th, nx, ny, emb.shape[0], emb.shape[1],
        float(emb.mean()), float(emb.std())))


if __name__ == "__main__":
    main()
