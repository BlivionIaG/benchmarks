# Compute cost and roofline: HI2 v6, HI2 v7, FITQ 2.0, and IQ4_NL

> **Model reference** `Qwen/Qwen4-35B-A3B` · **Hardware** RDNA1 V520, RDNA2 V620 (175 W), RDNA3 7900 XTX, Apple M5 Ultra · **Engines** `hix2`, `libllama.so` · **Measured** 2026-12-28

## TL;DR

[![Wave32 decode ALU cost per 4 weights and RDNA2 V620 roofline across single-pass and two-pass](charts/headline.png)](charts/headline.png)

- **Fastest single-pass RDNA decode?** `HI2 v6.0` `cid=9` uses 7.0 VALU cycles per 4 weights using one full-rate `v_mul_u32_u24`.
- **Why is FITQ 2.0 ALU-bound on RDNA?** Quarter-rate `v_mul_lo_u32` (4 cycles each) pushes `fq4` to 11.3 cycles and `fq6` to 17.3 cycles per 4 weights.
- **Why does two-pass matter at prefill?** `[INFERENCE]` Decoding once into INT8 raises modeled RDNA2 `M=2048` throughput from 16.9 to 23.4 TOP/s on `HI2 v7.0`.
- **Why does IQ4_NL lag in prefill?** A 32-weight FP16 scale adds 0.50 bpw and 128 inner-K FP32 rescales per 4,096 row.

| Dimension | Best | Value | Runner-up |
| --- | --- | --- | --- |
| RDNA VALU cost per 4 weights | `HI2 v6.0` `cid=9` | **7.0 cyc** | `HI2 v6.0` `cid=17/18` (9.0 cyc) |
| M5 Ultra VALU cost per 4 weights | `HI2 v6.0` `cid=9` | **7.0 cyc** | `FITQ 2.0` `fq4` (8.0 cyc) |
| Scale overhead (storage) | `HI2 v6.0` / `FITQ 2.0` | **0.016 bpw** | `HI2 v7.0` default (0.016 bpw) |
| Inner-K FP32 rescales (`K=4096`) | `HI2 v6.0` / `HI2 v7.0` default | **1×** (pure int32) | `FITQ 2.0` `fq4`/`fq6` (32×) |
| Modeled RDNA2 `M=2048` (1-pass) | `HI2 v6.0` `cid=9` | **19.6 TOP/s** | `HI2 v6.0` `cid=17/18` (18.6 TOP/s) |
| Modeled RDNA2 `M=2048` (2-pass) | `HI2 v6.0` `cid=9` | **24.0 TOP/s** | `HI2 v6.0` `cid=17/18` (23.9 TOP/s) |
| Modeled RDNA3 `M=2048` (2-pass) | `HI2 v6.0` `cid=9` | **114.2 TOP/s** | `FITQ 2.0` `fq4` (113.2 TOP/s) |
| Modeled M5U `M=2048` (1-pass) | `HI2 v6.0` `cid=9` | **53.9 TOP/s** | `FITQ 2.0` `fq4` (51.0 TOP/s) |
| Measured RDNA3 `64K` prefill | `HI2 v7.0` 3.75 (`hix2`) | **6,034 tok/s** | M5 Ultra `HI2 v7.0` (2,258.7 tok/s) |

---

## Contents

1. [Instruction level decode cost](#1-instruction-level-decode-cost)
2. [Roofline across decode and prefill](#2-roofline-across-decode-and-prefill)
3. [Format overhead and inner loop rescale tax](#3-format-overhead-and-inner-loop-rescale-tax)
4. [What to optimize next](#4-what-to-optimize-next)
5. [Reproducibility](#5-reproducibility)

---

## 1. Instruction level decode cost

On Wave32 RDNA1, RDNA2, and RDNA3, `v_mul_u32_u24` and `v_perm_b32` run at full rate (1 cycle per wave). By contrast, `v_mul_lo_u32` runs at quarter rate (4 cycles per wave). Apple M5 Ultra executes 32-bit integer multiplies at full rate, which changes the ranking between `FITQ 2.0` and `HI2 v7.0`. Counts below come from `hix2` kernel headers (`results/compute_model_inputs.json`).

| Format | `u24` mul | `mul_lo_u32` | Shift/mask/add/xor | `v_perm`/LUT | `ds_bpermute`/LDS | Outlier/rescale | RDNA total (4 wts) | M5U total (4 wts) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HI2 v6.0` `cid=9` (4.00) | 1.0 | 0.0 | 6.0 | 0.0 | 0.0 | 0.0 | **7.0 cyc** | **7.0 cyc** |
| `HI2 v6.0` `cid=17/18` (3.50) | 1.0 | 0.0 | 6.0 | 2.0 | 0.0 | 0.0 | 9.0 cyc | 9.0 cyc |
| `HI2 v7.0` default (`K_out=4`) | 1.0 | 0.0 | 6.0 | 2.0 | 0.0 | 1.5 | 10.5 cyc | 10.5 cyc |
| `HI2 v7.0` `blk_k=64` (Tier 2) | 1.0 | 0.0 | 6.0 | 2.0 | 0.0 | 4.2 | 13.2 cyc | 12.2 cyc |
| `FITQ 2.0` `fq4` (`q2`, 4.00) | 0.0 | 4.0 | 5.0 | 0.0 | 2.0 | 0.3 | 11.3 cyc | 8.0 cyc |
| `FITQ 2.0` `fq6` (`q3`/`q4`, 6.00) | 0.0 | 8.0 | 6.5 | 0.0 | 2.5 | 0.3 | 17.3 cyc | 10.5 cyc |
| `GGUF IQ4_NL` (4.50) | 0.0 | 0.0 | 4.0 | 3.0 | 1.0 | 2.8 | 10.8 cyc | 9.8 cyc |

`HI2 v6.0` `cid=9` needs zero LUTs and zero cross-lane shuffles per 4 weights. `FITQ 2.0` removes output unrotation (`rot_out=1`), but `kFitqCoarseK0` and `kFitqCoarseK1` introduce 4 cycles of `v_mul_lo_u32` on `q2` and 8 cycles on `q3`/`q4`. `HI2 v7.0` keeps the fast `u24` core while adding `K_out=4` outlier handling on `w13` and `OUTER_SVH` unrotation on `w2`.

<details markdown="1"><summary>Audited kernel source citations in hix2</summary>

- `HI2 v6.0` `cid=9`: `kernels/hip/quant/hix2_hi2_v6.h:153` (`hix2_v6_decode_cid9_k` uses `hix2_v6_umul24`, shifts, masks, add, xor).
- `HI2 v6.0` `cid=17/18`: `kernels/hip/quant/hix2_hi2_v6.h:181` (`hix2_v6_decode_cid17_k_fw1` adds two `hix2_v_perm_u32` codebook lookups).
- `HI2 v7.0` outlier strip and micro-exponent: `kernels/hip/quant/hi2_v7.hip:160` (`v7_micro_exp_pow2_f32`), line 191 (`k_out` dot), line 982 (`hix2_v7_strip_outliers`).
- `FITQ 2.0` coarse decode: `kernels/hip/quant/hix2_kir_fitq2.h:223` (`kFitqCoarseK0`, `kFitqCoarseK1`), line 590-593 (`x * kFitqCoarseK0[p]`, `fitq_nib`, fine-word `fitq_shfl`).
- `GGUF IQ4_NL`: 18 bytes per 32 weights (16 bytes of 4-bit codes plus 2 bytes of FP16 block scale), 16-entry non-linear LUT, zero Hadamard transform.

</details>

---

## 2. Roofline across decode and prefill

[![Cross-architecture decode bandwidth efficiency and M=2048 prefill TOP/s across RDNA1, RDNA2, RDNA3, and M5 Ultra](charts/hardware_comparison.png)](charts/hardware_comparison.png)

At `M=1` decode, all four formats are memory-bandwidth bound rather than ALU-bound. Measured receipts confirm this pattern: on RDNA1 `4× V520`, replacing AQL launch overhead with a persistent zero-LDS `FITQ 2.0` megakernel raised `16K` to `256K` decode by 32% to 54% and cut `256K` ITL by 24 ms (`hix2 #424`). On RDNA3 `7900 XTX`, `HI2 v7.0` 3.75 reached 6,034 tok/s `64K` prefill, 229.9 tok/s MTP decode, and 382.2 tok/s at `c=8` (`hix2 #436`). On Apple M5 Ultra, Metal 4 NAX tuning lifted `HI2 v7.0` 3.75 by 24% to 30% on decode and 28.9% on `64K` prefill to 2,258.7 tok/s (`hix2 #426`).

At high token counts (`M=64` to `2048`), RDNA1 and RDNA2 issue `sdot4` on the same VALU pipe that decodes weights. Single-pass kernels therefore compete for VALU slots every tile (`BM=32` or `64`). `[INFERENCE]` Two-pass `decode_to_i8` decodes weights once per matmul instead of once per M-tile, pushing modeled `M=2048` ceilings sharply higher across formats (`results/summary_tables.json`).

| Format | RDNA2 1-pass (TOP/s) | RDNA2 2-pass (TOP/s) | RDNA3 1-pass (TOP/s) | RDNA3 2-pass (TOP/s) | M5U 1-pass (TOP/s) | M5U 2-pass (TOP/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HI2 v6.0` `cid=9` (4.00) | 19.6 | 24.0 | 87.7 | 114.2 | 53.9 | **70.2** |
| `HI2 v6.0` `cid=17/18` (3.50) | 18.6 | 23.9 | 82.3 | 114.0 | 50.6 | 70.1 |
| `HI2 v7.0` default (`K_out=4`) | 16.9 | 23.4 | 73.7 | 111.4 | 45.3 | 68.5 |
| `HI2 v7.0` `blk_k=64` (Tier 2) | 13.8 | 22.3 | 58.7 | 106.1 | 37.3 | 65.3 |
| `FITQ 2.0` `fq4` (`q2`, 4.00) | 17.2 | 23.8 | 74.9 | 113.2 | 51.0 | 69.8 |
| `FITQ 2.0` `fq6` (`q3`/`q4`, 6.00) | 14.9 | 23.7 | 62.8 | 112.8 | 46.7 | 69.6 |
| `GGUF IQ4_NL` (4.50) | 14.5 | 22.1 | 62.6 | 105.0 | 39.8 | 64.6 |

All values above are analytical shared-VALU roofline projections at `M=2048` (`[INFERENCE]`), not direct kernel microbench timings. On Apple M5 Ultra, `FITQ 2.0` `fq4` leads `HI2 v7.0` default in single-pass (51.0 vs 45.3 TOP/s) because Apple silicon avoids the quarter-rate `v_mul_lo_u32` penalty while skipping `K_out=4` outlier stripping.

---

## 3. Format overhead and inner loop rescale tax

[![Per-weight bit budget breakdown and inner-K FP32 rescale frequency at K=4096](charts/format_overhead_anatomy.png)](charts/format_overhead_anatomy.png)

Storage overhead determines `M=1` bandwidth cost, while scale block size determines whether the inner K loop stays in pure `int32`.

| Format | Code bpw | Scale bpw | Outlier bpw | Meta bpw | Total bpw | `rot_in` / `rot_out` | Rescales (`K=4096`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `HI2 v6.0` `cid=9` | 4.000 | 0.016 | 0.000 | 0.020 | 4.036 | 128 / 1 | **1×** (pure int32) |
| `HI2 v6.0` `cid=17/18` | 3.500 | 0.016 | 0.000 | 0.020 | **3.536** | 128 / 1 | **1×** (pure int32) |
| `HI2 v7.0` default | 3.750 | 0.016 | 0.032 | 0.035 | 3.833 | 128 / 128 | **1×** (pure int32) |
| `HI2 v7.0` `blk_k=64` | 3.750 | 0.063 | 0.032 | 0.035 | 3.880 | 128 / 128 | 64× |
| `FITQ 2.0` `fq4` (`q2`) | 4.000 | 0.016 | 0.000 | 0.020 | 4.036 | 128 / 1 | 32× |
| `FITQ 2.0` `fq6` (`q3`/`q4`) | 6.000 | 0.016 | 0.000 | 0.020 | 6.036 | 128 / 1 | 32× |
| `GGUF IQ4_NL` | 4.000 | 0.500 | 0.000 | 0.000 | 4.500 | 1 / 1 | 128× |

Two effects dominate prefill efficiency:

- **Scale block size breaks integer accumulation:** `IQ4_NL` forces 128 FP32 conversions and multiplies per 4,096-element row, and `HI2 v7.0` Tier 2 (`blk_k=64`) forces 64. Keeping `blk_k=0` preserves one FP32 epilogue rescale per row.
- **Total bytes drive `M=1` speed:** `IQ4_NL` spends 11.1% of its bytes (0.50 bpw) on FP16 scales, raising memory traffic above 3.75-4.00 bpw `HI2` and `FITQ 2.0` weights despite having no Hadamard rotation.

---

## 4. What to optimize next

[![Analytical optimization waterfalls for HI2 v7.0 and FITQ 2.0 on RDNA2 V620 175W](charts/optimization_roadmap.png)](charts/optimization_roadmap.png)

All waterfall savings below are analytical `[INFERENCE]` targets on RDNA2 V620 (175 W, `M=2048`, baseline index = 100) to prioritize microbench screening before full `262K` runs.

### HI2 v7.0 priority queue

| Priority | Target kernel / file | Bottleneck removed | Est. prefill impact | Tradeoff / risk |
| --- | --- | --- | ---: | --- |
| P0 | `hi2_v7.hip` two-pass `decode_to_i8` | Repeated per-tile decode in single-pass `sdot4`/`WMMA_i8` | -18% layer time | Needs scratch VRAM for staged INT8 tiles (`M>=64`) |
| P1 | `hi2_v7.hip` fuse `hix2_v7_strip_outliers` | Separate launch + raw-act memory pass for `K_out=4` | -7.5% layer time | Adds VGPR pressure, audit `<=96` SGPR |
| P1 | `hi2_v7` pack / loader | Per-step `inv_col_scale` multiply inside hot kernels | -4.0% layer time | Fold into row scale or adjacent RMSNorm at pack time |
| P2 | `Hix2Hi2V7MoeExpertEntry` | Extra pointer chase per expert in batched MoE | -3.5% layer time | Requires flat SoA descriptor table |
| Guard | Keep `blk_k=0` default | Tier-2 `blk_k=64` exits pure-`int32` prefill loop | Avoids +25% cost | Gate `blk_k!=0` behind explicit opt-in only |

### FITQ 2.0 priority queue

| Priority | Target kernel / file | Bottleneck removed | Est. prefill impact | Tradeoff / risk |
| --- | --- | --- | ---: | --- |
| P0 | `hix2_kir_fitq2.h` replace `v_mul_lo_u32` | Quarter-rate 32-bit multiplies (4-8 cyc per 4 wts) | -19.5% layer time | Needs exact split-16/`u24` or L1 LUT bit-parity check |
| P0 | `hix2_kir_fitq2.h` two-pass `decode_to_i8` | Shared-VALU contention against `sdot4`/`WMMA_i8` | -14.0% layer time | Gate on `M>=64`/`128` after microbench crossover |
| P1 | `hix2_kir_fitq2.h` hoist fine loads | `ds_bpermute_b32` latency and bank conflicts | -5.5% layer time | Verify `0v/0s` spills across `gfx1011`/`1030`/`1100` |
| P1 | Persistent decode megakernel | Already +32% to +54% on RDNA1 (`#424`) | Decode win | Extend to RDNA2/3 and DeepSeek-V4.1 `FITQ 2.0` |
| P2 | `FITQ 2.0` `int8row` PLE table | BF16 PLE uses 38.15 GiB vs 19.85 GiB `int8row` | -3.0% / -18.3 GiB | Re-check Qwen4 KLD once converted |

Note that `HI2 v7.0` and `FITQ 2.0` both stay below `IQ4_NL` in scale overhead (`0.016` vs `0.50` bpw). On DeepSeek-V4.1 (moving to `FITQ 2.0`-first optimization), replacing `v_mul_lo_u32` in `hix2_kir_fitq2.h` and deploying two-pass `decode_to_i8` alongside the persistent decode megakernel target both prefill and decode ceilings directly.

---

## 5. Reproducibility

Run the deterministic model and chart generator from the repository root:

```bash
uv run --no-project --with matplotlib --with numpy python3 quant-compute-cost-hi2-fitq2-iq4/scripts/make_charts.py
```

Artifacts:

- Inputs and measured anchors: [results/compute_model_inputs.json](results/compute_model_inputs.json)
- Computed summary tables (byte-identical across reruns): [results/summary_tables.json](results/summary_tables.json)
- Chart script: [scripts/make_charts.py](scripts/make_charts.py)
- Charts: [charts/headline.png](charts/headline.png), [charts/hardware_comparison.png](charts/hardware_comparison.png), [charts/format_overhead_anatomy.png](charts/format_overhead_anatomy.png), [charts/optimization_roadmap.png](charts/optimization_roadmap.png)
- Paired quality benchmark referenced here: [../qwen4-35b-a3b-quant-quality/REPORT.md](../qwen4-35b-a3b-quant-quality/REPORT.md)

<details markdown="1"><summary>Analytical roofline formulas</summary>

- Total bits per weight: `bpw = code_bpw + scale_bpw + outlier_bpw + meta_bpw`.
- Bandwidth ceiling (TOP/s): `2 * M * bw_eff / (bpw / 8) / 1000` (includes INT8 staging traffic in two-pass mode).
- Shared-VALU single-pass ceiling (TOP/s): `mac_ceiling * (tile_bm * mac_cyc) / (tile_bm * mac_cyc + valu_cyc * singlepass_extra_alu_factor * overlap_discount)`.
- Two-pass ceiling (TOP/s): `min(bw_ceiling, mac_ceiling * (M * mac_cyc) / (M * mac_cyc + valu_cyc * overlap_discount))`, with `mac_cyc = 0.25` cycles per weight per token on RDNA1/2 `sdot4` and `0.12` on RDNA3 `WMMA_i8` / M5U NAX.
- `overlap_discount = 1.0` on RDNA1/2 (shared VALU issue) and `0.65` on RDNA3/M5U (partial overlap).

</details>
