// Minimal full-vocab logit evaluator for GGUF models against exact token-ID windows.
// Usage: dump_gguf_logits <model.gguf> <tokens.i32> <n_win> <seq_len> <out_logps.f32_or_f16> [n_batch=512] [use_f16=1]
// Output format: raw contiguous [n_win, seq_len-1, n_vocab] log_softmax floats (f16 IEEE or f32).
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static inline uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t r = (mant + (1u << (shift - 1))) >> shift;
        return uint16_t(sign | r);
    } else if (exp >= 31) {
        return uint16_t(sign | 0x7C00u);
    }
    uint32_t h = sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13);
    return uint16_t(h);
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <model.gguf> <tokens.i32> <n_win> <seq_len> <out_logps> [n_batch=512] [use_f16=1] [win_limit=n_win]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * tok_path   = argv[2];
    const int n_win         = std::atoi(argv[3]);
    const int seq_len       = std::atoi(argv[4]);
    const char * out_path   = argv[5];
    const int n_batch       = argc > 6 ? std::atoi(argv[6]) : 512;
    const int use_f16       = argc > 7 ? std::atoi(argv[7]) : 1;
    const int win_limit     = argc > 8 ? std::atoi(argv[8]) : n_win;

    std::vector<int32_t> tokens(size_t(n_win) * seq_len);
    {
        std::ifstream f(tok_path, std::ios::binary);
        if (!f || !f.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * sizeof(int32_t))) {
            fprintf(stderr, "Failed to read %zu int32 tokens from %s\n", tokens.size(), tok_path);
            return 1;
        }
    }

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "Failed to load model %s\n", model_path); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    fprintf(stderr, "Loaded model: n_vocab=%d, n_win=%d (limit=%d), seq_len=%d, n_batch=%d, use_f16=%d\n",
            n_vocab, n_win, win_limit, seq_len, n_batch, use_f16);

    auto cparams = llama_context_default_params();
    cparams.n_ctx   = uint32_t(seq_len);
    cparams.n_batch = uint32_t(n_batch);
    cparams.n_ubatch = uint32_t(n_batch);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "Failed to init context\n"); return 1; }

    std::ofstream out(out_path, std::ios::binary);
    if (!out) { fprintf(stderr, "Failed to open %s\n", out_path); return 1; }

    // Write tiny 32-byte header? No, raw flat tensor for zero-ambiguity numpy/torch memmap + print metadata.
    std::vector<float> row_f32(n_vocab);
    std::vector<uint16_t> row_f16(n_vocab);
    double nll_sum = 0.0;
    int64_t nll_cnt = 0;

    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    for (int w = 0; w < win_limit; ++w) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const int32_t * wtok = tokens.data() + size_t(w) * seq_len;
        double w_nll = 0.0;
        for (int pos = 0; pos < seq_len - 1; pos += n_batch) {
            int cur = std::min(n_batch, (seq_len - 1) - pos);
            batch.n_tokens = cur;
            for (int i = 0; i < cur; ++i) {
                batch.token[i]     = wtok[pos + i];
                batch.pos[i]       = pos + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = 1;
            }
            if (llama_decode(ctx, batch) != 0) {
                fprintf(stderr, "llama_decode failed at win=%d pos=%d\n", w, pos);
                return 1;
            }
            for (int i = 0; i < cur; ++i) {
                const float * lg = llama_get_logits_ith(ctx, i);
                if (!lg) { fprintf(stderr, "NULL logits at win=%d pos=%d i=%d\n", w, pos, i); return 1; }
                float mx = lg[0];
                for (int v = 1; v < n_vocab; ++v) if (lg[v] > mx) mx = lg[v];
                double se = 0.0;
                for (int v = 0; v < n_vocab; ++v) se += std::exp(double(lg[v] - mx));
                const float lse = mx + float(std::log(se));
                for (int v = 0; v < n_vocab; ++v) {
                    float lp = lg[v] - lse;
                    row_f32[v] = lp;
                    if (use_f16) row_f16[v] = f32_to_f16(lp);
                }
                const int tgt = wtok[pos + i + 1];
                w_nll += -double(row_f32[tgt]);
                if (use_f16) out.write(reinterpret_cast<const char *>(row_f16.data()), size_t(n_vocab) * 2);
                else         out.write(reinterpret_cast<const char *>(row_f32.data()), size_t(n_vocab) * 4);
            }
        }
        nll_sum += w_nll;
        nll_cnt += (seq_len - 1);
        fprintf(stderr, "  win %2d/%d done: win_ppl=%.4f (running_ppl=%.4f)\n",
                w + 1, win_limit, std::exp(w_nll / (seq_len - 1)), std::exp(nll_sum / nll_cnt));
    }
    fprintf(stderr, "FINAL PPL=%.4f over %lld tokens -> %s\n",
            std::exp(nll_sum / nll_cnt), (long long)nll_cnt, out_path);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
