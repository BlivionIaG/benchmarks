#!/usr/bin/env python3
"""Exact full-vocab (V=200,058) logit evaluation of Inkling-2-Mini HI2 v7.0 (3.75bpw, plain8 dense/lm_head)
vs official thinkingmachines/Inkling-2-Mini teacher on Apple M5 Ultra (MPS/CPU).

Matches hix2/src/model/inkling2/layer0.zig, hi2/zig/src/quantizer/port/qad_inkling2_engine.zig,
qad_inkling2_ops.zig, and dsv_source.zig:decodeNvfp4 line-for-line.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
DOMAINS = ("wikitext2", "chat_reasoning", "agentic_coding", "tool_use", "deep_research", "long_tail")


def load_hi2v7_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    lib.hi2v7_decode_matrix_i8.argtypes = [
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int8),
    ]
    lib.hi2v7_decode_matrix_i8.restype = ctypes.c_int32
    lib.hi2v6_fill_signs_f32.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hi2v7_seed_col.restype = ctypes.c_uint32
    lib.hi2v7_seed_row_v6.restype = ctypes.c_uint32
    return lib


def make_hadamard(n: int, device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / (n ** 0.5)).to(device)


def get_signs(lib, n: int, seed: int, device) -> torch.Tensor:
    arr = np.empty(n, dtype=np.float32)
    lib.hi2v6_fill_signs_f32(n, seed, 0, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return torch.from_numpy(arr).to(device)


def fwht_rows_right(w: torch.Tensor, s_col: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    r, c = w.shape
    return (w.view(r, c // 128, 128) @ h128).view(r, c) * s_col[None, :]


def inv_fwht_rows_left(w: torch.Tensor, s_row: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    r, c = w.shape
    return s_row[:, None] * (h128 @ w.view(r // 128, 128, c)).view(r, c)


def fwht_vec(x: torch.Tensor, s_col: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    d = orig[-1]
    xf = x.reshape(-1, d)
    out = ((xf * s_col[None, :]).view(xf.shape[0], d // 128, 128) @ h128).view(xf.shape[0], d)
    return out.view(*orig)


def inv_fwht_vec(y: torch.Tensor, s_row: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    n, d = y.shape
    return (y.view(n, d // 128, 128) @ h128).view(n, d) * s_row[None, :]


def pertok_sym_int8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax(dim=-1, keepdim=True)
    inv = torch.where(amax > 0.0, 127.0 / amax.clamp(min=1e-30), torch.zeros_like(amax))
    xq = torch.round(x * inv).clamp(-127.0, 127.0)
    return xq * (amax / 127.0)


def decode_mat_i8(lib, sf, prefix: str, rows: int, cols: int) -> tuple[int, np.ndarray]:
    cid = int(sf.get_tensor(f"{prefix}.hi2v7_uniform_cid").item())
    codes_t = sf.get_tensor(f"{prefix}.hi2v7_codes")
    codes = np.ascontiguousarray(codes_t.view(torch.int32).numpy().view(np.uint32))
    out_i8 = np.empty((rows, cols), dtype=np.int8)
    rc = lib.hi2v7_decode_matrix_i8(
        cid,
        codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        codes.size,
        rows,
        cols,
        out_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    if rc != 0:
        raise RuntimeError(f"hi2v7_decode_matrix_i8 failed rc={rc} cid={cid} prefix={prefix}")
    return cid, out_i8


def decode_teacher_expert_pair(sf_src, layer_idx: int, n_exp: int, inter: int, h: int):
    """Exact match to dsv_source.zig for both NVFP4 (L0..19) and MXFP8 (L20..23)."""
    pref = f"model.llm.layers.{layer_idx}.mlp.experts"
    keys = set(sf_src.keys())
    if f"{pref}.w13_weight_amax" in keys:
        w13_u8 = sf_src.get_tensor(f"{pref}.w13_weight")
        w13_sc = sf_src.get_tensor(f"{pref}.w13_weight_scale").float()
        w13_amax = sf_src.get_tensor(f"{pref}.w13_weight_amax").float()
        w13_denom = float(sf_src.get_tensor(f"{pref}.w13_weight_outer_scale_denominator").item())
        w2_u8 = sf_src.get_tensor(f"{pref}.w2_weight")
        w2_sc = sf_src.get_tensor(f"{pref}.w2_weight_scale").float()
        w2_amax = sf_src.get_tensor(f"{pref}.w2_weight_amax").float()
        w2_denom = float(sf_src.get_tensor(f"{pref}.w2_weight_outer_scale_denominator").item())
        def unpack_nvfp4(u8_t, sc_t, amax_t, denom):
            E, R, Cp = u8_t.shape
            lo = FP4_LUT[(u8_t & 0x0F).long()]
            hi = FP4_LUT[((u8_t >> 4) & 0x0F).long()]
            w = torch.stack([lo, hi], dim=-1).view(E, R, Cp * 2)
            g = (amax_t / denom).view(E, 1, 1)
            bs = (sc_t * g).repeat_interleave(16, dim=-1)
            return w * bs
        w13_full = unpack_nvfp4(w13_u8, w13_sc, w13_amax, w13_denom)
        w2 = unpack_nvfp4(w2_u8, w2_sc, w2_amax, w2_denom).contiguous()
    else:
        # MXFP8: F8_E4M3 weights + UE8M0 block-32 scales (2^(u - 127))
        def unpack_mxfp8(wf8, sc_u8):
            wf = wf8.float()
            bs = torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8.int() - 127)
            return wf * bs.repeat_interleave(32, dim=-1)
        w13_full = unpack_mxfp8(sf_src.get_tensor(f"{pref}.w13_weight"), sf_src.get_tensor(f"{pref}.w13_weight_scale"))
        w2 = unpack_mxfp8(sf_src.get_tensor(f"{pref}.w2_weight"), sf_src.get_tensor(f"{pref}.w2_weight_scale")).contiguous()
    w13 = torch.cat([w13_full[:, 0::2, :], w13_full[:, 1::2, :]], dim=1).contiguous()
    return w13, w2


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    return y if w is None else y * w.float()


def attn_res_mix(blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
    # blocks: list of [T, H], partial: [T, H], query: [H]
    states = torch.stack(blocks + [partial], dim=0).float()  # [ns, T, H]
    inv_rms = torch.rsqrt(states.pow(2).mean(dim=-1) + eps)  # [ns, T]
    scaling = 1.0 / math.sqrt(states.shape[-1])
    dots = torch.einsum("sth,h->st", states, query.float())
    scores = dots * inv_rms * scaling  # [ns, T]
    probs = torch.softmax(scores, dim=0)  # [ns, T]
    return torch.einsum("st,sth->th", probs * inv_rms, states)


def msg_gate_mix(hidden: torch.Tensor, msg: torch.Tensor, wd: torch.Tensor, wf: torch.Tensor, wg: torch.Tensor, eps: float) -> torch.Tensor:
    h_n = rms_norm(hidden, None, eps)
    m_n = rms_norm(msg, None, eps)
    cat = torch.cat([h_n, m_n], dim=-1)
    g_low = F.linear(cat, wd.float())
    fg = torch.tanh(F.linear(g_low, wf.float()))
    mg = torch.tanh(F.linear(g_low, wg.float()))
    return (1.0 - fg) * hidden.float() + mg * msg.float()


def static_causal_sconv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # x: [T, C], w: [C, 4] (oldest..newest)
    T, C = x.shape
    xf = x.float()
    xp = F.pad(xf.T.unsqueeze(0), (3, 0))  # [1, C, T+3]
    wf = w.float().view(C, 1, 4)
    y = F.conv1d(xp, wf, groups=C)[0].T
    return (y + xf) * (1.0 / math.sqrt(5.0))


def dynamic_causal_sconv(x: torch.Tensor, static_w: torch.Tensor, dyn_w: torch.Tensor, num_heads: int) -> torch.Tensor:
    # x: [T, C], static_w: [4, C] (newest..oldest), dyn_w: [T, nkv, 4]
    T, C = x.shape
    hd = C // num_heads
    xf = x.float()
    xp = F.pad(xf.T.unsqueeze(0), (3, 0))[0]  # [C, T+3]
    # Build lagged taps: tap0=t (newest), tap1=t-1, tap2=t-2, tap3=t-3
    x0 = xf
    x1 = xp[:, 2 : 2 + T].T
    x2 = xp[:, 1 : 1 + T].T
    x3 = xp[:, 0:T].T
    # dyn_w expanded along head_dim: [T, C, 4]
    dw = dyn_w.float().repeat_interleave(hd, dim=1)
    sw = static_w.float()
    out = (
        x0 * (sw[0][None, :] + dw[:, :, 0])
        + x1 * (sw[1][None, :] + dw[:, :, 1])
        + x2 * (sw[2][None, :] + dw[:, :, 2])
        + x3 * (sw[3][None, :] + dw[:, :, 3])
        + x0
    ) * (1.0 / 3.0)
    return out


def rel_attn_forward(
    q_raw: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    rel_proj_t: torch.Tensor,
    sinks: torch.Tensor,
    gate_raw: torch.Tensor,
    nh: int,
    nkv: int,
    hd: int,
    d_rel: int,
    rel_extent: int,
    window: int,
    qk_clip: float,
    rel_clip: float,
    log_alpha: float,
    log_n_floor: float,
    rms_eps: float,
) -> torch.Tensor:
    T = q_raw.shape[0]
    groups = nh // nkv
    attn_scale = 1.0 / math.sqrt(hd)
    dev = q_raw.device

    pos = torch.arange(T, device=dev, dtype=torch.float32)
    if window == 0:
        tau = 1.0 + log_alpha * torch.log(torch.clamp((pos + 1.0) / log_n_floor, min=1.0))
    else:
        tau = torch.ones(T, device=dev, dtype=torch.float32)

    q = q_raw.float().view(T, nh, hd) * q_scale.float().view(1, nh, hd)
    qn = q.norm(dim=-1, keepdim=True)
    qm = torch.clamp(qk_clip / (qn + 1e-6), max=1.0) * tau.view(T, 1, 1) * attn_scale
    q = (q * qm).permute(1, 0, 2)  # [nh, T, hd]

    k = k_conv.float().view(T, nkv, hd)
    kn = k.norm(dim=-1, keepdim=True)
    km = torch.clamp(qk_clip / (kn + 1e-6), max=1.0)
    k = (k * km).permute(1, 0, 2)  # [nkv, T, hd]
    k = k.repeat_interleave(groups, dim=0)  # [nh, T, hd]

    v = v_conv.float().view(T, nkv, hd)
    v_inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
    v = (v * v_inv).permute(1, 0, 2)  # [nkv, T, hd]
    v = v.repeat_interleave(groups, dim=0)  # [nh, T, hd]

    r = rel_raw.float().view(T, nh, d_rel) * rel_scale.float().view(1, nh, d_rel)
    rn = r.norm(dim=-1, keepdim=True)
    rm = torch.clamp(rel_clip / (rn + 1e-6), max=1.0) * tau.view(T, 1, 1)
    r = (r * rm).permute(1, 0, 2)  # [nh, T, d_rel]

    # Exact causal/sliding mask + relative position bias + sink logit
    scores = torch.matmul(q, k.transpose(-1, -2))  # [nh, T, T]
    t_idx = torch.arange(T, device=dev)
    dist = t_idx[:, None] - t_idx[None, :]  # [T, T]
    valid = dist >= 0
    if window > 0:
        valid = valid & (dist < window)
    rel_span = min(rel_extent, T)
    if rel_span > 0:
        rb = torch.matmul(r, rel_proj_t[:rel_span].float().T)  # [nh, T, rel_span]
        d_clamped = dist.clamp(0, rel_span - 1)
        rb_mat = rb.gather(2, d_clamped.unsqueeze(0).expand(nh, T, T))
        rb_mask = (dist >= 0) & (dist < rel_span) & valid
        scores = scores + torch.where(rb_mask.unsqueeze(0), rb_mat, torch.zeros_like(rb_mat))

    neg_inf = torch.tensor(-1e30, device=dev, dtype=torch.float32)
    scores = torch.where(valid.unsqueeze(0), scores, neg_inf)
    sink_col = sinks.float().T.unsqueeze(-1)  # [nh, T, 1]
    scores_with_sink = torch.cat([scores, sink_col], dim=-1)  # [nh, T, T+1]
    probs = torch.softmax(scores_with_sink, dim=-1)[..., :T]  # [nh, T, T]
    o = torch.matmul(probs, v).permute(1, 0, 2).reshape(T, nh * hd)
    return o * torch.sigmoid(gate_raw.float())


def softcapped_swiglu(gu: torch.Tensor, g_cap: float, u_cap: float) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    cg = g_cap * torch.tanh(g / g_cap)
    cu = u_cap * torch.tanh(u / u_cap)
    return (cg * torch.sigmoid(g)) * cu


class Inkling2Runner:
    def __init__(self, cfg: dict, mode: str, src_dir: Path, run_dir: Path | None, lib_path: str, device: str):
        self.cfg = cfg
        self.tc = cfg["text_config"]
        self.mode = mode  # "teacher", "wonly", "a8"
        self.dev = torch.device(device)
        self.compute_dtype = torch.bfloat16 if self.dev.type == "mps" else torch.float32
        self.src_sf = safe_open(str(src_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu")
        self.is_quant = mode != "teacher"
        self.use_a8 = mode == "a8"

        self.H = int(self.tc["hidden_size"])
        self.I = int(self.tc["intermediate_size"])
        self.L = int(self.tc["num_hidden_layers"])
        self.nh = int(self.tc["num_attention_heads"])
        self.nkv = int(self.tc["num_key_value_heads"])
        self.hd = int(self.tc["head_dim"])
        self.q_dim = self.nh * self.hd
        self.kv_dim = self.nkv * self.hd
        self.d_rel = int(self.tc["d_rel"])
        self.rel_extent = int(self.tc["rel_extent"])
        self.sw_size = int(self.tc["sliding_window_size"])
        self.local_set = set(int(x) for x in self.tc["local_layer_ids"])
        self.n_blk = int(self.tc["n_layers_per_attn_res_block"])
        self.n_exp = int(self.tc["n_routed_experts"])
        self.top_k = int(self.tc["num_experts_per_tok"])
        self.route_scale = float(self.tc["route_scale"])
        self.g_cap = float(self.tc["mlp_gate_softcap"])
        self.u_cap = float(self.tc["mlp_up_softcap"])
        self.logit_cap = float(self.tc["final_logit_softcapping"])
        self.qk_clip = float(self.tc["qk_l2_clip_threshold"])
        self.rel_clip = float(self.tc["rel_l2_clip_threshold"])
        self.log_alpha = float(self.tc["log_scaling_alpha"])
        self.log_n_floor = float(self.tc["log_scaling_n_floor"])
        self.rms_eps = float(self.tc["rms_norm_eps"])
        self.unpadded_vocab = int(self.tc["unpadded_vocab_size"])
        lc = self.tc["loop_config"]
        self.loop_start = int(lc["core_start"])
        self.loop_end = int(lc["core_end"])
        self.loop_passes = int(lc["num_passes"])
        self.sched = self._build_schedule()

        if self.is_quant:
            assert run_dir is not None
            self.run_dir = run_dir
            self.static_sf = safe_open(str(run_dir / "static.safetensors"), framework="pt", device="cpu")
            self.lib = load_hi2v7_lib(lib_path)
            self.h128 = make_hadamard(128, self.dev)
            seed_col = self.lib.hi2v7_seed_col()
            seed_row = self.lib.hi2v7_seed_row_v6()
            self.s_col_H = get_signs(self.lib, self.H, seed_col, self.dev)
            self.s_col_Q = get_signs(self.lib, self.q_dim, seed_col, self.dev)
            self.s_col_I = get_signs(self.lib, self.I, seed_col, self.dev)
            self.s_row_H = get_signs(self.lib, self.H, seed_row, self.dev)
        else:
            self.static_sf = None
            self.lib = None

        self._load_all_weights()

    def _build_schedule(self):
        out = []
        for l in range(self.loop_start):
            out.append((l, 0, False, (l % self.n_blk) == 0, l in self.local_set))
        for p in range(self.loop_passes):
            for l in range(self.loop_start, self.loop_end):
                out.append((l, p, p > 0, (l % self.n_blk) == 0, l in self.local_set))
        for l in range(self.loop_end, self.L):
            out.append((l, 0, False, (l % self.n_blk) == 0, l in self.local_set))
        assert len(out) == 48
        return out

    def _get_static(self, key: str) -> torch.Tensor:
        sf = self.static_sf if self.static_sf is not None else self.src_sf
        return sf.get_tensor(key)

    def _load_plain8_or_bf16(self, prefix: str, rows: int, cols: int) -> tuple[torch.Tensor, bool]:
        if self.is_quant:
            cid, i8_np = decode_mat_i8(self.lib, self.static_sf, prefix, rows, cols)
            assert cid == 23, f"expected plain8 cid=23 on {prefix}, got {cid}"
            rs = self.static_sf.get_tensor(f"{prefix}.hi2v7_row_scale").float().to(self.dev)
            w_rot = torch.from_numpy(i8_np).to(self.dev, dtype=torch.float32) * rs[:, None]
            if self.use_a8:
                return w_rot.to(self.compute_dtype), True
            sc = self.s_col_H if cols == self.H else self.s_col_Q
            w_deq = fwht_rows_right(w_rot, sc, self.h128)
            return w_deq.to(self.compute_dtype), False
        return self.src_sf.get_tensor(f"{prefix}.weight").to(self.dev, dtype=self.compute_dtype), False

    def _linear(self, x: torch.Tensor, w_pair: tuple[torch.Tensor, bool]) -> torch.Tensor:
        w, is_rot_a8 = w_pair
        if is_rot_a8:
            sc = self.s_col_H if x.shape[-1] == self.H else self.s_col_Q
            xr = fwht_vec(x.float(), sc, self.h128)
            xa = pertok_sym_int8(xr).to(self.compute_dtype)
            return F.linear(xa, w).float()
        return F.linear(x.to(self.compute_dtype), w).float()

    def _load_all_weights(self):
        t0 = time.monotonic()
        print(f"Loading Inkling-2-Mini weights mode={self.mode} dev={self.dev} dtype={self.compute_dtype}...", flush=True)
        self.embed = self._get_static("model.llm.embed.weight").to(self.dev, dtype=torch.float32)
        self.embed_norm = self._get_static("model.llm.embed_norm.weight").to(self.dev, dtype=torch.float32)
        self.final_norm = self._get_static("model.llm.norm.weight").to(self.dev, dtype=torch.float32)
        self.out_ar_q = self._get_static("model.llm.attn_res.output_query").to(self.dev, dtype=torch.float32)
        self.cp_q = self._get_static("model.llm.middle_cycle_cross_pass_queries").to(self.dev, dtype=torch.float32)
        self.cp_kv_q = self._get_static("model.llm.middle_cycle_cross_pass_kv_queries").to(self.dev, dtype=torch.float32)
        unembed_full_rows = 201024
        self.lm_head = self._load_plain8_or_bf16("model.llm.unembed", unembed_full_rows, self.H)
        # Slice to unpadded_vocab=200058 cleanly
        self.lm_head = (self.lm_head[0][: self.unpadded_vocab].contiguous(), self.lm_head[1])

        self.layers = []
        for l in range(self.L):
            is_sliding = l in self.local_set
            lp = f"model.llm.layers.{l}"
            ld = {
                "w_q": self._load_plain8_or_bf16(f"{lp}.attn.wq_du", self.q_dim, self.H),
                "w_k": self._load_plain8_or_bf16(f"{lp}.attn.wk_dv", self.kv_dim, self.H),
                "w_v": self._load_plain8_or_bf16(f"{lp}.attn.wv_dv", self.kv_dim, self.H),
                "w_o": self._load_plain8_or_bf16(f"{lp}.attn.wo_ud", self.H, self.q_dim),
                "w_gate": self._load_plain8_or_bf16(f"{lp}.attn.gate_attn", self.q_dim, self.H),
                "w_rel": self._get_static(f"{lp}.attn.wr_du.weight").to(self.dev, dtype=self.compute_dtype),
                "w_sink": self._get_static(f"{lp}.attn.attn_sink_proj.weight").to(self.dev, dtype=self.compute_dtype),
                "q_sc": self._get_static(f"{lp}.attn.q_l2_clip.scale").to(self.dev, dtype=torch.float32).reshape(-1),
                "r_sc": self._get_static(f"{lp}.attn.rel_l2_clip.scale").to(self.dev, dtype=torch.float32).reshape(-1),
                "rel_proj_t": self._get_static(f"{lp}.attn.rel_logits_proj.proj").to(self.dev, dtype=torch.float32).T.contiguous(),
                "pa_cw": self._get_static(f"{lp}.attn_sconv.weight").to(self.dev, dtype=torch.float32).squeeze(1),
                "pm_cw": self._get_static(f"{lp}.mlp_sconv.weight").to(self.dev, dtype=torch.float32).squeeze(1),
                "mlp_ar_q": self._get_static(f"model.llm.attn_res.mlp_queries.{l}").to(self.dev, dtype=torch.float32),
                "attn_ar_q": self._get_static(f"model.llm.attn_res.attn_queries.{l-1}").to(self.dev, dtype=torch.float32) if l > 0 else None,
                "mlp_norm": self._get_static(f"{lp}.mlp_norm.weight").to(self.dev, dtype=torch.float32),
                "w_router": self._get_static(f"{lp}.mlp.gate.weight").to(self.dev, dtype=torch.float32),
                "router_bias": self._get_static(f"{lp}.mlp.gate.bias").to(self.dev, dtype=torch.float32),
            }
            if is_sliding:
                ld["attn_norm"] = self._get_static(f"{lp}.attn_norm.weight").to(self.dev, dtype=torch.float32)
                ld["k_sw"] = self._get_static(f"{lp}.attn.k_sconv.weight").to(self.dev, dtype=torch.float32).squeeze(1)
                ld["v_sw"] = self._get_static(f"{lp}.attn.v_sconv.weight").to(self.dev, dtype=torch.float32).squeeze(1)
            else:
                ld["q_norm"] = self._get_static(f"{lp}.q_input_norm.weight").to(self.dev, dtype=torch.float32)
                ld["k_norm"] = self._get_static(f"{lp}.k_input_norm.weight").to(self.dev, dtype=torch.float32)
                ld["v_norm"] = self._get_static(f"{lp}.v_input_norm.weight").to(self.dev, dtype=torch.float32)
                ld["k_sw"] = self._get_static(f"{lp}.attn.k_sconv.static_w").to(self.dev, dtype=torch.float32)
                ld["v_sw"] = self._get_static(f"{lp}.attn.v_sconv.static_w").to(self.dev, dtype=torch.float32)
                ld["k_dw"] = self._get_static(f"{lp}.attn.k_sconv.weight_proj").to(self.dev, dtype=self.compute_dtype)
                ld["v_dw"] = self._get_static(f"{lp}.attn.v_sconv.weight_proj").to(self.dev, dtype=self.compute_dtype)

            if self.loop_start <= l < self.loop_end:
                ld["ctrls"] = {
                    tag: (
                        self._get_static(f"{lp}.controllers.{tag}.down_weight").to(self.dev, dtype=torch.float32),
                        self._get_static(f"{lp}.controllers.{tag}.forget_weight").to(self.dev, dtype=torch.float32),
                        self._get_static(f"{lp}.controllers.{tag}.gain_weight").to(self.dev, dtype=torch.float32),
                    )
                    for tag in ("attn", "k", "v", "mlp")
                }

            # Load routed experts (teacher NVFP4 or HI2 v7.0)
            if self.is_quant:
                lpath = self.run_dir / f"layer_{l:02d}.safetensors"
                w13_list = []
                w2_list = []
                oi_list = []
                ow_list = []
                with safe_open(str(lpath), framework="pt", device="cpu") as sf_l:
                    keys_l = set(sf_l.keys())
                    for ei in range(self.n_exp):
                        p13 = f"L{l}.moe.e{ei}.w13"
                        cid13, i8_13 = decode_mat_i8(self.lib, sf_l, p13, 2 * self.I, self.H)
                        rs13 = sf_l.get_tensor(f"{p13}.hi2v7_row_scale").float().to(self.dev)
                        w13_rot = torch.from_numpy(i8_13).to(self.dev, dtype=torch.float32) * rs13[:, None]
                        if self.use_a8:
                            w13_list.append(w13_rot.to(self.compute_dtype))
                        else:
                            w13_list.append(fwht_rows_right(w13_rot, self.s_col_H, self.h128).to(self.compute_dtype))
                        if f"{p13}.hi2v7_out_idx" in keys_l:
                            oi = sf_l.get_tensor(f"{p13}.hi2v7_out_idx").long().to(self.dev)
                            ow = sf_l.get_tensor(f"{p13}.hi2v7_out_w").float().to(self.dev)
                            osc = sf_l.get_tensor(f"{p13}.hi2v7_out_scale").float().to(self.dev)
                            oi_list.append(oi)
                            ow_list.append((ow * osc[:, None]).to(self.compute_dtype))
                        else:
                            oi_list.append(None)
                            ow_list.append(None)

                        p2 = f"L{l}.moe.e{ei}.w2"
                        cid2, i8_2 = decode_mat_i8(self.lib, sf_l, p2, self.H, self.I)
                        rs2 = sf_l.get_tensor(f"{p2}.hi2v7_row_scale").float().to(self.dev)
                        w2_rot = torch.from_numpy(i8_2).to(self.dev, dtype=torch.float32)
                        if self.use_a8:
                            w2_list.append((w2_rot, rs2.to(self.dev)))
                        else:
                            w2_deq = inv_fwht_rows_left(fwht_rows_right(w2_rot, self.s_col_I, self.h128), self.s_row_H, self.h128) * rs2[:, None]
                            w2_list.append((w2_deq.to(self.compute_dtype), None))
                ld["w13"] = w13_list
                ld["w2"] = w2_list
                ld["oi"] = oi_list
                ld["ow"] = ow_list
            else:
                w13_t, w2_t = decode_teacher_expert_pair(self.src_sf, l, self.n_exp, self.I, self.H)
                ld["w13_t"] = w13_t.to(self.dev, dtype=self.compute_dtype)
                ld["w2_t"] = w2_t.to(self.dev, dtype=torch.float32).to(self.compute_dtype)
            self.layers.append(ld)
            if (l + 1) % 6 == 0:
                print(f"  loaded {l+1}/{self.L} layers [{time.monotonic()-t0:.1f}s]", flush=True)
        print(f"All {self.L} layers loaded in {time.monotonic()-t0:.1f}s", flush=True)

    @torch.no_grad()
    def forward_logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [T] on cpu or dev
        ids = token_ids.to(self.dev, dtype=torch.long)
        T = ids.shape[0]
        cur = rms_norm(self.embed.index_select(0, ids), self.embed_norm, self.rms_eps)
        blocks: list[torch.Tensor] = []
        pre_cur = None
        n_pre = 0
        prev_cur = None
        prev_blocks: list[torch.Tensor] = []

        for l, p_idx, has_msgs, is_boundary, is_sliding in self.sched:
            ld = self.layers[l]
            if p_idx == 0 and l == self.loop_start:
                n_pre = len(blocks)
                pre_cur = cur.clone()
            if has_msgs and l == self.loop_start:
                prev_cur = cur.clone()
                prev_blocks = [b.clone() for b in blocks[n_pre + 1 :]]
                cur = pre_cur.clone()
                blocks = blocks[:n_pre]

            # Cross-pass messages
            msgs = None
            if has_msgs:
                jo = l - self.loop_start
                m_q = attn_res_mix(prev_blocks, prev_cur, self.cp_q[2 * jo], self.rms_eps)
                m_m = attn_res_mix(prev_blocks, prev_cur, self.cp_q[2 * jo + 1], self.rms_eps)
                m_k = attn_res_mix(prev_blocks, prev_cur, self.cp_kv_q[2 * jo], self.rms_eps)
                m_v = attn_res_mix(prev_blocks, prev_cur, self.cp_kv_q[2 * jo + 1], self.rms_eps)
                msgs = (m_q, m_k, m_v, m_m)

            # Stage A: attn_res + optional msg_gate + norm
            if l == 0:
                hq = rms_norm(cur, ld["attn_norm"], self.rms_eps)
                hk = hq
                hv = hq
            else:
                arq = ld["attn_ar_q"]
                if is_sliding:
                    ar_q = attn_res_mix(blocks, cur, arq, self.rms_eps)
                    nw = ld["attn_norm"]
                    if has_msgs:
                        cs = ld["ctrls"]
                        hq = rms_norm(msg_gate_mix(ar_q, msgs[0], *cs["attn"], self.rms_eps), nw, self.rms_eps)
                        hk = rms_norm(msg_gate_mix(ar_q, msgs[1], *cs["k"], self.rms_eps), nw, self.rms_eps)
                        hv = rms_norm(msg_gate_mix(ar_q, msgs[2], *cs["v"], self.rms_eps), nw, self.rms_eps)
                    else:
                        hq = rms_norm(ar_q, nw, self.rms_eps)
                        hk = hq
                        hv = hq
                else:
                    ar_q = attn_res_mix(blocks, cur, arq[0], self.rms_eps)
                    ar_k = attn_res_mix(blocks, cur, arq[1], self.rms_eps)
                    ar_v = attn_res_mix(blocks, cur, arq[2], self.rms_eps)
                    if has_msgs:
                        cs = ld["ctrls"]
                        hq = rms_norm(msg_gate_mix(ar_q, msgs[0], *cs["attn"], self.rms_eps), ld["q_norm"], self.rms_eps)
                        hk = rms_norm(msg_gate_mix(ar_k, msgs[1], *cs["k"], self.rms_eps), ld["k_norm"], self.rms_eps)
                        hv = rms_norm(msg_gate_mix(ar_v, msgs[2], *cs["v"], self.rms_eps), ld["v_norm"], self.rms_eps)
                    else:
                        hq = rms_norm(ar_q, ld["q_norm"], self.rms_eps)
                        hk = rms_norm(ar_k, ld["k_norm"], self.rms_eps)
                        hv = rms_norm(ar_v, ld["v_norm"], self.rms_eps)

            qr = self._linear(hq, ld["w_q"])
            kr = self._linear(hk, ld["w_k"])
            vr = self._linear(hv, ld["w_v"])
            gr = self._linear(hq, ld["w_gate"])
            rr = F.linear(hq.to(self.compute_dtype), ld["w_rel"]).float()
            sk = F.linear(hq.to(self.compute_dtype), ld["w_sink"]).float()

            if is_sliding:
                kc = static_causal_sconv(kr, ld["k_sw"])
                vc = static_causal_sconv(vr, ld["v_sw"])
            else:
                db_k = F.linear(hk.to(self.compute_dtype), ld["k_dw"]).float().view(T, self.nkv, 4)
                kc = dynamic_causal_sconv(kr, ld["k_sw"], db_k, self.nkv)
                db_v = F.linear(hv.to(self.compute_dtype), ld["v_dw"]).float().view(T, self.nkv, 4)
                vc = dynamic_causal_sconv(vr, ld["v_sw"], db_v, self.nkv)

            ao = rel_attn_forward(
                qr, kc, vc, ld["q_sc"], rr, ld["r_sc"], ld["rel_proj_t"], sk, gr,
                self.nh, self.nkv, self.hd, self.d_rel, self.rel_extent,
                self.sw_size if is_sliding else 0,
                self.qk_clip, self.rel_clip, self.log_alpha, self.log_n_floor, self.rms_eps,
            )
            ob = self._linear(ao, ld["w_o"])
            oc = static_causal_sconv(ob, ld["pa_cw"])
            if is_boundary:
                blocks.append(cur)
                res = oc
            else:
                res = cur + oc

            # Stage D3: MLP attn_res + optional msg_gate + mlp_norm
            ar_m = attn_res_mix(blocks, res, ld["mlp_ar_q"], self.rms_eps)
            if has_msgs:
                xm = rms_norm(msg_gate_mix(ar_m, msgs[3], *ld["ctrls"]["mlp"], self.rms_eps), ld["mlp_norm"], self.rms_eps)
            else:
                xm = rms_norm(ar_m, ld["mlp_norm"], self.rms_eps)

            # Router (exact match to sigmoidRouterTopk)
            r_scores = torch.sigmoid(F.linear(xm, ld["w_router"]))
            _, top_ids = torch.topk(r_scores + ld["router_bias"][None, :], self.top_k, dim=-1)
            sel_scores = r_scores.gather(1, top_ids)
            top_wts = sel_scores * (self.route_scale / (sel_scores.sum(dim=-1, keepdim=True) + 1e-20))

            # Routed MoE
            ym = torch.zeros_like(xm)
            flat_ids = top_ids.view(-1)
            flat_tok = torch.arange(T, device=self.dev).unsqueeze(1).expand(T, self.top_k).reshape(-1)
            flat_w = top_wts.view(-1)
            order = torch.argsort(flat_ids)
            sorted_ids = flat_ids[order]
            counts = torch.bincount(sorted_ids, minlength=self.n_exp).tolist()
            off = 0
            if self.is_quant:
                w13_l, w2_l, oi_l, ow_l = ld["w13"], ld["w2"], ld["oi"], ld["ow"]
                for ei, cnt in enumerate(counts):
                    if cnt == 0: continue
                    sel = order[off : off + cnt]
                    off += cnt
                    ti = flat_tok[sel]
                    wt = flat_w[sel]
                    xo = xm.index_select(0, ti)
                    if self.use_a8:
                        xr = fwht_vec(xo, self.s_col_H, self.h128)
                        xa = pertok_sym_int8(xr).to(self.compute_dtype)
                        gu = F.linear(xa, w13_l[ei]).float()
                    else:
                        gu = F.linear(xo.to(self.compute_dtype), w13_l[ei]).float()
                    if oi_l[ei] is not None:
                        gu = gu + F.linear(xo.index_select(1, oi_l[ei]).to(self.compute_dtype), ow_l[ei]).float()
                    mid = softcapped_swiglu(gu, self.g_cap, self.u_cap)
                    w2_mat, w2_rs = w2_l[ei]
                    if self.use_a8:
                        mr = fwht_vec(mid, self.s_col_I, self.h128)
                        ma = pertok_sym_int8(mr).to(self.compute_dtype)
                        y_rot = F.linear(ma, w2_mat.to(self.compute_dtype)).float()
                        ye = inv_fwht_vec(y_rot, self.s_row_H, self.h128) * w2_rs[None, :]
                    else:
                        ye = F.linear(mid.to(self.compute_dtype), w2_mat).float()
                    ym.index_add_(0, ti, ye * wt[:, None])
            else:
                w13_t, w2_t = ld["w13_t"], ld["w2_t"]
                for ei, cnt in enumerate(counts):
                    if cnt == 0: continue
                    sel = order[off : off + cnt]
                    off += cnt
                    ti = flat_tok[sel]
                    wt = flat_w[sel]
                    xo = xm.index_select(0, ti).to(self.compute_dtype)
                    gu = F.linear(xo, w13_t[ei]).float()
                    mid = softcapped_swiglu(gu, self.g_cap, self.u_cap).to(self.compute_dtype)
                    ye = F.linear(mid, w2_t[ei]).float()
                    ym.index_add_(0, ti, ye * wt[:, None])

            mc = static_causal_sconv(ym, ld["pm_cw"])
            cur = res + mc

        h_out = attn_res_mix(blocks, cur, self.out_ar_q, self.rms_eps)
        h_out = rms_norm(h_out, self.final_norm, self.rms_eps)
        logits = self._linear(h_out, self.lm_head)
        return self.logit_cap * torch.tanh(logits / self.logit_cap)


def score_and_dump(runner: Inkling2Runner, meta: dict, win_limit: int, out_f16: Path | None, ref_f16: Path | None, out_json: Path | None):
    ids_list = meta["ids"][:win_limit]
    doms = meta["win_domains"][:win_limit]
    V = runner.unpadded_vocab

    f_out = out_f16.open("wb") if out_f16 is not None else None
    f_ref = ref_f16.open("rb") if ref_f16 is not None else None
    by_dom = {d: {"nll_ref": 0.0, "nll_q": 0.0, "kl": 0.0, "kl_vals": [], "jsd": 0.0, "t1_agree": 0, "t5_agree": 0, "ear": 0.0, "n": 0} for d in DOMAINS}
    all_kl = []
    nll_self = 0.0
    n_self = 0
    t_all = time.monotonic()

    try:
        for wi, (dom, ids_t) in enumerate(zip(doms, ids_list)):
            tw = time.monotonic()
            lg = runner.forward_logits(ids_t)[:-1].float()  # [L-1, V]
            if not torch.isfinite(lg).all():
                raise RuntimeError(f"Non-finite logits in mode={runner.mode} win={wi}")
            lp_q = torch.log_softmax(lg, dim=-1).cpu()
            tgt = ids_t[1:]
            w_nll = -lp_q.gather(1, tgt[:, None]).sum().item()
            w_n = int(tgt.numel())
            nll_self += w_nll
            n_self += w_n
            w_ppl = math.exp(w_nll / w_n)
            if f_out is not None:
                lp_q.to(torch.float16).numpy().tofile(f_out)

            extra = ""
            if f_ref is not None:
                raw_r = np.fromfile(f_ref, dtype=np.float16, count=w_n * V)
                lp_r = torch.from_numpy(raw_r.reshape(w_n, V)).float()
                p = lp_r.exp()
                q = lp_q.exp()
                m = 0.5 * (p + q)
                log_m = m.clamp_min(1e-30).log()
                kl_tok = (p * (lp_r - lp_q)).sum(-1)
                jsd_tok = 0.5 * (p * (lp_r - log_m)).sum(-1) + 0.5 * (q * (lp_q - log_m)).sum(-1)
                ear_tok = torch.minimum(p, q).sum(-1)
                r_t1 = lp_r.argmax(-1)
                q_t1 = lp_q.argmax(-1)
                t1_ag = int((r_t1 == q_t1).sum().item())
                t5_ag = int((lp_q.topk(5, dim=-1).indices == r_t1[:, None]).any(dim=-1).sum().item())
                kl_np = kl_tok.numpy()
                d = by_dom[dom]
                d["nll_ref"] += -lp_r.gather(1, tgt[:, None]).sum().item()
                d["nll_q"] += w_nll
                d["kl"] += float(kl_np.sum())
                d["kl_vals"].append(kl_np)
                all_kl.append(kl_np)
                d["jsd"] += float(jsd_tok.sum().item())
                d["t1_agree"] += t1_ag
                d["t5_agree"] += t5_ag
                d["ear"] += float(ear_tok.sum().item())
                d["n"] += w_n
                extra = f" kld={float(kl_np.mean()):.5f} t1_ag={100*t1_ag/w_n:.2f}%"
            print(f"  [{runner.mode}] win {wi+1:2d}/{len(ids_list)} ({dom:14s}, n={w_n}): ppl={w_ppl:.4f} run_ppl={math.exp(nll_self/n_self):.4f}{extra} [{time.monotonic()-tw:.1f}s]", flush=True)
    finally:
        if f_out is not None: f_out.close()
        if f_ref is not None: f_ref.close()

    pooled_ppl = math.exp(nll_self / n_self)
    print(f"FINAL [{runner.mode}] PPL={pooled_ppl:.4f} over {n_self} tokens in {time.monotonic()-t_all:.1f}s", flush=True)

    if out_json is not None and f_ref is not None:
        out_dom = {}
        pool = {k: 0.0 for k in ("nll_ref", "nll_q", "kl", "jsd", "t1_agree", "t5_agree", "ear", "n")}
        for dom in DOMAINS:
            d = by_dom[dom]
            if d["n"] == 0: continue
            n = d["n"]
            for k in pool: pool[k] += d[k]
            pr, pq = math.exp(d["nll_ref"] / n), math.exp(d["nll_q"] / n)
            flips = int(n - d["t1_agree"])
            out_dom[dom] = {
                "tokens": n,
                "ppl_teacher": round(pr, 4),
                "ppl": round(pq, 4),
                "ppl_ratio": round(pq / pr, 5),
                "kld": round(d["kl"] / n, 6),
                "med_kld": round(float(np.median(np.concatenate(d["kl_vals"]))), 6),
                "jsd": round(d["jsd"] / n, 6),
                "top1_agree_pct": round(100.0 * d["t1_agree"] / n, 3),
                "top1_disagree_pct": round(100.0 * flips / n, 3),
                "top1_flips": flips,
                "top5_agree_pct": round(100.0 * d["t5_agree"] / n, 3),
                "expected_accept_pct": round(100.0 * d["ear"] / n, 3),
            }
        n = int(pool["n"])
        pr, pq = math.exp(pool["nll_ref"] / n), math.exp(pool["nll_q"] / n)
        flips_all = int(n - pool["t1_agree"])
        res = {
            "mode": runner.mode,
            "teacher": "thinkingmachines/Inkling-2-Mini (NVFP4 experts, BF16/F32 dense)",
            "candidate": "BlivionIaG/Inkling-2-Mini-HI2-v7-3.75bpw",
            "vocab_size": V,
            "windows_sha256": meta["ids_sha256"],
            "pooled": {
                "tokens": n,
                "windows": len(ids_list),
                "ppl_teacher": round(pr, 4),
                "ppl": round(pq, 4),
                "ppl_ratio": round(pq / pr, 5),
                "kld": round(pool["kl"] / n, 6),
                "med_kld": round(float(np.median(np.concatenate(all_kl))), 6),
                "jsd": round(pool["jsd"] / n, 6),
                "top1_agree_pct": round(100.0 * pool["t1_agree"] / n, 3),
                "top1_disagree_pct": round(100.0 * flips_all / n, 3),
                "top1_flips": flips_all,
                "top5_agree_pct": round(100.0 * pool["t5_agree"] / n, 3),
                "expected_accept_pct": round(100.0 * pool["ear"] / n, 3),
            },
            "by_domain": out_dom,
        }
        out_json.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res["pooled"], indent=2), flush=True)
        return res
    return {"mode": runner.mode, "pooled_ppl": round(pooled_ppl, 4), "tokens": n_self, "elapsed_s": round(time.monotonic() - t_all, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=os.path.expanduser("~/models/Inkling-2-Mini"))
    ap.add_argument("--run-dir", default=os.path.expanduser("~/w4a8_runs/inkling2_hi2v7_375_plain8"))
    ap.add_argument("--windows", default=os.path.expanduser("~/w4a8_runs/inkling2_eval/eval_windows_inkling2_18.pt"))
    ap.add_argument("--lib", default="/tmp/hi2v7_dec_lib/libhi2v7_dec.dylib")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/w4a8_runs/inkling2_eval"))
    ap.add_argument("--modes", default="teacher,wonly,a8")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--win-limit", type=int, default=18)
    ap.add_argument("--keep-f16", action="store_true")
    ap.add_argument("--lock-path", default=os.path.expanduser("~/w4a8_runs/m5u_compute.lock"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path(args.src_dir)
    run_dir = Path(args.run_dir)
    cfg = json.loads((src_dir / "config.json").read_text())
    meta = torch.load(args.windows, weights_only=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    lock_f = open(args.lock_path, "a+")
    fcntl.flock(lock_f, fcntl.LOCK_EX)
    lock_f.seek(0); lock_f.truncate()
    lock_f.write(f"pid={os.getpid()} tag=inkling2_hi2v7_exact_eval started={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    lock_f.flush()
    try:
        ref_f16 = out_dir / "teacher_logps.f16"
        if "teacher" in modes:
            r = Inkling2Runner(cfg, "teacher", src_dir, None, args.lib, args.device)
            tres = score_and_dump(r, meta, args.win_limit, ref_f16, None, None)
            (out_dir / "teacher_ppl.json").write_text(json.dumps(tres, indent=2) + "\n")
            del r
            if args.device == "mps": torch.mps.empty_cache()

        for m in ("wonly", "a8"):
            if m not in modes: continue
            r = Inkling2Runner(cfg, m, src_dir, run_dir, args.lib, args.device)
            out_json = out_dir / f"inkling2_375_plain8_pt_{m}_vs_teacher.json"
            score_and_dump(r, meta, args.win_limit, None, ref_f16, out_json)
            del r
            if args.device == "mps": torch.mps.empty_cache()

        if not args.keep_f16 and ref_f16.exists():
            ref_f16.unlink()
            print(f"Deleted temp {ref_f16}", flush=True)
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()
        try:
            os.unlink(args.lock_path)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
