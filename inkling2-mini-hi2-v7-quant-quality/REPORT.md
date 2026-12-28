# Inkling-2-Mini quantization quality: HI2 v7.0 (3.75 bpw, plain8 dense/lm_head)

> **Model** `thinkingmachines/Inkling-2-Mini` · **Format** `HI2 v7.0` (`safetensors`) · **Quantizer** `BlivionIaG/hi2@7c3ff78` (`PR #185`) · **Packer** `BlivionIaG/hix2@3e2ebdc7` (`PR #430`) · **Measured** 2026-12-28

## TL;DR

[![Inkling-2-Mini HI2 v7.0 per-domain KLD and footprint](charts/headline.png)](charts/headline.png)

- **Checkpoint:** [`BlivionIaG/Inkling-2-Mini-HI2-v7-3.75bpw`](https://huggingface.co/BlivionIaG/Inkling-2-Mini-HI2-v7-3.75bpw) — **`13.92 GiB`** across `27` safetensors shards (`29,012` tensors, zero `.hix2pack` files), with byte-exact BF16 `vision.safetensors` (`422` tensors) and `mtp.safetensors` (DSpark/MTP).
- **Exact full-vocab retention (`V = 200,058`, `36,735` tokens, `W+A8`):** **`0.010391`** Mean KLD, **`0.003668`** Med KLD, **`0.002552`** JSD, **`95.977%`** Top-1 agree (`1,478` flips), **`99.992%`** Top-5 agree (`36,732/36,735`), **`96.515%`** expected acceptance, PPL **`3.8948`** vs teacher **`3.8744`** (`1.00525×`).
- **Tiny A8 activation cost:** `W-only` scores `0.009968` Mean KLD (`96.110%` Top-1, `96.590%` ExpAcc), so FWHT-128 `pertok_sym_int8` adds only **`+0.000423` nats/tok**.

| Dimension | `W-only` | `W+A8` (`pertok_sym_int8`) |
| --- | ---: | ---: |
| Total safetensors size | `13.9204 GiB` | `13.9204 GiB` |
| Mean routed expert BPW | `3.7500` | `3.7500` |
| Teacher PPL (`36,735` tokens) | `3.8744` | `3.8744` |
| Candidate PPL | `3.8943` (`1.00513×`) | `3.8948` (`1.00525×`) |
| Mean KLD (nats/tok) | `0.009968` | `0.010391` |
| Median KLD (nats/tok) | `0.003577` | `0.003668` |
| JSD (nats/tok) | `0.002436` | `0.002552` |
| Top-1 agree / flips | `96.110%` (`1,429`) | `95.977%` (`1,478`) |
| Top-5 agree | `99.992%` | `99.992%` |
| Expected acceptance | `96.590%` | `96.515%` |

---

## 1. Methodology & Teacher Note

Every candidate runs teacher-forced forward passes on Apple M5 Ultra (MPS `bfloat16` compute, `float32` accumulation for `attn_res`, `rms_norm`, `softmax`, `log_softmax`, `sconv`, `l2_clip`, router, logit softcapping, and KL/JSD scoring) over **`18` frozen natural windows across `6` domains** (`datasets/eval_windows_inkling2_18.json`, `min_len = 1950`, `max_len = 2048`, zero padding, **`36,735` predicted positions**, `ids_sha256 = e4508dad1dd401a51a2aa59d74e29cfaa2d64b90c41880bd384980e52ae19326`).

- **Teacher provenance:** The official [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) checkpoint stores routed MoE experts in **NVFP4** on layers `0–19` and **MXFP8** on layers `20–23`, with BF16/F32 dense weights. `scripts/eval_inkling2_exact.py` decodes both formats matching `hi2`'s `dsv_source.zig`.
- **Candidate decode:** All `24 × 128 × 2` routed expert matrices and all `121` core `plain8` dense/`lm_head` matrices are decoded via `hi2`'s canonical `hi2_v7.zig` C-ABI library (`libhi2v7_dec.dylib`). `W+A8` applies FWHT-128 rotation + per-token symmetric INT8 quantization on every `hi2v7` linear input.

---

## 2. Per-Domain Full-Vocab Results (`V = 200,058`)

[![Distribution retention across domains for W+A8](charts/agreement.png)](charts/agreement.png)

### `W+A8` (`pertok_sym_int8`)

| Domain | Tokens | Teacher PPL | Cand PPL | PPL Ratio | Mean KLD | Med KLD | JSD | Top-1 Agree | Top-1 Flips | Top-5 Agree | Expected Accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wikitext2` | `6,141` | `7.1801` | `7.2425` | `1.00869` | `0.011891` | `0.005406` | `0.002927` | `95.147%` | `298` | `100.000%` | `95.882%` |
| `chat_reasoning` | `6,030` | `3.9606` | `3.9579` | `0.99932` | `0.006128` | `0.003270` | `0.001530` | `96.534%` | `209` | `100.000%` | `97.060%` |
| `agentic_coding` | `6,141` | `2.9268` | `2.9367` | `1.00338` | `0.008866` | `0.001567` | `0.002177` | `96.613%` | `208` | `100.000%` | `97.139%` |
| `tool_use` | `6,141` | `2.8190` | `2.8222` | `1.00117` | `0.008089` | `0.001786` | `0.001989` | `96.352%` | `224` | `99.967%` | `97.102%` |
| `deep_research` | `6,141` | `3.9836` | `4.0439` | `1.01516` | `0.019578` | `0.006377` | `0.004740` | `94.822%` | `318` | `99.984%` | `95.271%` |
| `long_tail` | `6,141` | `3.6204` | `3.6340` | `1.00377` | `0.007719` | `0.003978` | `0.001929` | `96.401%` | `221` | `100.000%` | `96.647%` |

### `W-only`

| Domain | Tokens | Teacher PPL | Cand PPL | PPL Ratio | Mean KLD | Med KLD | JSD | Top-1 Agree | Top-1 Flips | Top-5 Agree | Expected Accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wikitext2` | `6,141` | `7.1801` | `7.2379` | `1.00805` | `0.011249` | `0.005254` | `0.002786` | `95.245%` | `292` | `100.000%` | `95.955%` |
| `chat_reasoning` | `6,030` | `3.9606` | `3.9588` | `0.99954` | `0.005986` | `0.003241` | `0.001495` | `96.551%` | `208` | `100.000%` | `97.099%` |
| `agentic_coding` | `6,141` | `2.9268` | `2.9436` | `1.00575` | `0.008640` | `0.001519` | `0.002123` | `96.759%` | `199` | `100.000%` | `97.184%` |
| `tool_use` | `6,141` | `2.8190` | `2.8213` | `1.00084` | `0.008129` | `0.001739` | `0.001987` | `96.483%` | `216` | `99.967%` | `97.111%` |
| `deep_research` | `6,141` | `3.9836` | `4.0287` | `1.01134` | `0.018076` | `0.005737` | `0.004292` | `95.343%` | `286` | `99.984%` | `95.535%` |
| `long_tail` | `6,141` | `3.6204` | `3.6393` | `1.00521` | `0.007658` | `0.004014` | `0.001915` | `96.287%` | `228` | `100.000%` | `96.667%` |

---

## 3. HI2 v7.0 Codec Allocation, Footprint & Layerwise QAD

[![Layerwise QAD validation MSE](charts/layerwise_qad.png)](charts/layerwise_qad.png)
[![Expert codec allocation](charts/codec_mix.png)](charts/codec_mix.png)

- **Calibration:** `hi2-v7-curated-real-v1` (`524,288` train / `16,384` eval real tokens across `15` categories, `0` synthetic tokens, `manifest_sha256 = 71040917f93b83661cf380b374d5665408c5412598661e1942b034be7f4dbaca`, `final_kl_enabled = false`).
- **48-visit looped Hessian pooling:** `L0–L5` (×1), `L6–L17` (×3 with `attn_res` and cross-pass `msg_queries`/`msg_gate`), `L18–L23` (×1).
- **QAD outcome:** `24/24` layers accepted, `0` skipped steps, `0` dead columns reported (`steps = 200`, `batch = 4`, `seq_len = 2048`, `l2_reg = 0.01`, `eval_every = 25`, `rfs_a = 0.060`). Wall time on Apple M5 Ultra: `6h23m58s` (`09:42:48Z → 16:06:46Z`).
- **Shard breakdown (`13.9204 GiB` total, `27` shards, `29,012` tensors):**
  - `layer_00..23.safetensors`: `10.7472 GiB` (`avg_layer_bpw = 3.7500`)
  - `static.safetensors`: `1.9882 GiB` (`121` `plain8` groups: `unembed`, `wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `gate_attn`; `0` leaked legacy BF16; sensitive tensors verbatim BF16/F32)
  - `vision.safetensors`: `0.5928 GiB` (`422` BF16 tensors verified byte-exact vs source)
  - `mtp.safetensors`: `0.5921 GiB` (DSpark/MTP verified byte-exact SHA-256 vs source)

| Codec ID | Format / BPW | Experts | Share |
| ---: | --- | ---: | ---: |
| `17` | `u24_p3sum_k3p25` (`3.25`) | `1,093` | `35.58%` |
| `38` | `u24_p3sum_k3p5` (`3.50`) | `517` | `16.83%` |
| `18` | `u24_p3sum_k3p75` (`3.75`) | `472` | `15.36%` |
| `9` | `u24_tri_k4` (`4.00`) | `387` | `12.60%` |
| `10` | `u24_tri_k4p25` (`4.25`) | `529` | `17.22%` |
| `23` | `plain8` (`8.00`) | `74` | `2.41%` |

---

## 4. Artifacts & Reproducibility

- **Raw JSONs:** `results/inkling2_375_plain8_pt_wonly_vs_teacher.json`, `results/inkling2_375_plain8_pt_a8_vs_teacher.json`, `results/teacher_ppl.json`, `results/hi2v7_report.json`, `results/qad.json`, `results/tensor_sha256_manifest.json`.
- **Frozen windows:** `datasets/eval_windows_inkling2_18.json`.
- **Scripts:** `scripts/prepare_eval_windows.py`, `scripts/eval_inkling2_exact.py`, `scripts/make_charts.py`.
