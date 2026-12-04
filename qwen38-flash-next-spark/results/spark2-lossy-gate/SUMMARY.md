# Lossy-change gate: fast-vs-exact (flashnext)

`VERDICT fast-vs-exact (flashnext): undecided | speed x2.111 [2.034, 2.193] | L1 KL 0.0673 vs floor 0.0132 (excess +0.0541 [+0.0472, +0.0609]), argmax 92.1% (floor 96.1%), worst multilingual +0.1120 | L2 tok/round x1.335 [1.256, 1.420]`

Candidate: profile `fast` + `{'HIBANA_HF_CACHE': '/srv/bench/hf-cache', 'HIBANA_RESULTS': '/srv/bench/hibana-results', 'HIBANA_CUDA_ARCH': '12.1a', 'HIBANA_W3_CHECKPOINT': '/srv/bench/hibana-results/w3-checkpoints/flashnext-current'}`; baseline: profile `exact` + `{'HIBANA_HF_CACHE': '/srv/bench/hf-cache', 'HIBANA_RESULTS': '/srv/bench/hibana-results', 'HIBANA_CUDA_ARCH': '12.1a'}`.
Engine `1e8234f776807c1eb0f17f34afe39fe7017c1543`, engine source sha256 b38a4090eb54, gate source 1e8234f776807c1eb0f17f34afe39fe7017c1543, evals d6e559d968. Batch size 1 (layers 1-2), 4 streams (layer 3), greedy, prompts `lossy-v1` (sha256 22efc1107ba5). Baseline arm: `/srv/bench/hibana-results/reviews/lossy-gate-baselines/flashnext-exact-477dcede3de0`.

Why: layer 3 has not run

## Layer 1: distribution distance (decode path, 64 rows per forward; floor: baseline at 32 rows)

| domain | positions | KL | floor KL | excess KL [95%] | argmax | floor argmax | within floor |
|---|---:|---:|---:|---:|---:|---:|---|
| code | 3072 | 0.0242 | 0.0064 | +0.0178 [+0.0147, +0.0209] | 96.52% | 98.24% | no |
| math | 2048 | 0.0181 | 0.0046 | +0.0135 [+0.0102, +0.0171] | 97.22% | 98.58% | no |
| prose | 2048 | 0.0801 | 0.0193 | +0.0608 [+0.0540, +0.0683] | 88.96% | 94.53% | no |
| multilingual | 4096 | 0.1331 | 0.0211 | +0.1120 [+0.1018, +0.1222] | 86.35% | 93.82% | no |
| structured | 1024 | 0.0233 | 0.0069 | +0.0164 [+0.0113, +0.0219] | 96.68% | 97.66% | no |
| chat | 934 | 0.0483 | 0.0129 | +0.0354 [+0.0268, +0.0451] | 93.15% | 95.93% | no |
| all | 13222 | 0.0673 | 0.0132 | +0.0541 [+0.0472, +0.0609] | 92.08% | 96.14% | no |

## Layer 2: speculation health (in-process, batch 1, paired per prompt)

| measure | candidate / baseline [95%] | floor (baseline repeat) |
|---|---:|---:|
| decode_tps | x2.1112 [2.0343, 2.1927] | x1.0096 [1.0090, 1.0103] |
| tok_per_round | x1.3347 [1.2560, 1.4203] | x1.0000 [1.0000, 1.0000] |
| round_ms | x0.6322 [0.6138, 0.6511] | x0.9904 [0.9898, 0.9911] |

Tokens per round 3.127 -> 4.019; relaxed acceptances 7.3% of emitted tokens. By domain: chat x1.223, code x1.511, math x1.576, multilingual x1.195, prose x1.189, structured x1.543

Rules: `tools/lossy_gate.py` docstring and CONTRIBUTING.md (Judge a lossy option).
