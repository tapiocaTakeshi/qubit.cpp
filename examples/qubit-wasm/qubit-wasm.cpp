// Minimal C API to run Qubit Fox (neuroquantum) in the browser with WebAssembly.
// JavaScript drives generation one token at a time so it can stream text and stop at any point.
//
//   qubit_load(path, n_ctx)             -> 0 on success
//   qubit_start(text, n_predict, temp, seed) -> number of prompt tokens, or < 0 on error
//   qubit_next()                        -> next chunk of complete UTF-8 text, or NULL when finished
//   qubit_n_generated()                 -> tokens generated in the current run
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define QUBIT_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define QUBIT_EXPORT extern "C"
#endif

static llama_model *     g_model = nullptr;
static llama_context *   g_ctx   = nullptr;
static llama_sampler *   g_smpl  = nullptr;
static llama_batch_ext * g_batch = nullptr;
static const llama_vocab * g_vocab = nullptr;

static int g_n_ctx       = 0;
static int g_n_pos       = 0;   // tokens already in the KV cache
static int g_n_batch     = 0;   // tokens in the batch waiting to be evaluated
static int g_n_remaining = 0;   // tokens still allowed in this run
static int g_n_generated = 0;
static bool g_need_decode = false; // the batch holds a token that has not been evaluated yet
static std::string g_pending;     // bytes of an incomplete UTF-8 character
static std::string g_out;

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static void batch_set_tokens(const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(g_batch);
    g_n_batch = n_tokens;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(g_batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(g_batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(g_batch, n_tokens - 1, true);
}

// length of the longest prefix of s that does not end inside a UTF-8 character
static size_t utf8_complete_prefix(const std::string & s) {
    // find the start of the last character (at most 3 continuation bytes back)
    size_t start = s.size();
    for (int i = 0; i < 4 && start > 0; ++i) {
        --start;
        if ((static_cast<unsigned char>(s[start]) & 0xC0) != 0x80) {
            break;
        }
    }
    if (start == s.size()) {
        return s.size();
    }
    const unsigned char c = s[start];
    size_t need = 1;
    if      ((c & 0xE0) == 0xC0) need = 2;
    else if ((c & 0xF0) == 0xE0) need = 3;
    else if ((c & 0xF8) == 0xF0) need = 4;
    return s.size() - start >= need ? s.size() : start;
}

QUBIT_EXPORT int qubit_load(const char * path, int n_ctx) {
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    g_model = llama_model_load_from_file(path, mparams);
    if (!g_model) {
        return -1;
    }
    g_vocab = llama_model_get_vocab(g_model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = n_ctx;
    cparams.n_batch = n_ctx;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        return -2;
    }
    g_n_ctx = (int) llama_n_ctx(g_ctx);
    g_batch = llama_batch_ext_init(g_ctx);
    return 0;
}

QUBIT_EXPORT int qubit_start(const char * text, int n_predict, float temp, uint32_t seed) {
    if (!g_ctx) {
        return -1;
    }
    // Qubit Fox: no automatic BOS, control tokens such as <bof><s> are parsed from the text
    const int32_t len = (int32_t) strlen(text);
    int n_prompt = -llama_tokenize(g_vocab, text, len, nullptr, 0, false, true);
    if (n_prompt <= 0 || n_prompt >= g_n_ctx) {
        return -2;
    }
    std::vector<llama_token> tokens(n_prompt);
    if (llama_tokenize(g_vocab, text, len, tokens.data(), n_prompt, false, true) < 0) {
        return -2;
    }

    if (g_smpl) {
        llama_sampler_free(g_smpl);
    }
    g_smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    // same order and settings as llama-server with --repeat-penalty 1.2 --top-k 40 --top-p 0.9
    llama_sampler_chain_add(g_smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(g_vocab), 64, 1.2f, 0.0f, 0.0f));
    llama_sampler_chain_add(g_smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(g_smpl, llama_sampler_init_top_p(0.9f, 1));
    if (temp <= 0.0f) {
        llama_sampler_chain_add(g_smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(g_smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_dist(seed));
    }
    for (llama_token t : tokens) {
        llama_sampler_accept(g_smpl, t);
    }

    llama_memory_clear(llama_get_memory(g_ctx), true);
    batch_set_tokens(tokens.data(), n_prompt, 0);
    g_n_pos       = 0;
    g_need_decode = true;
    g_n_generated = 0;
    g_pending.clear();

    const int room = g_n_ctx - n_prompt;
    g_n_remaining = n_predict < room ? n_predict : room;
    return n_prompt;
}

static bool is_stop_piece(const std::string & piece) {
    return piece == "</s>" || piece == "<eof>";
}

QUBIT_EXPORT const char * qubit_next(void) {
    g_out.clear();
    while (g_out.empty()) {
        if (g_n_remaining <= 0 || !g_need_decode) {
            break;
        }
        if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, g_batch)) {
            g_n_remaining = 0;
            break;
        }
        g_n_pos += g_n_batch;
        g_need_decode = false;

        const llama_token id = llama_sampler_sample(g_smpl, g_ctx, -1);
        if (llama_vocab_is_eog(g_vocab, id)) {
            g_n_remaining = 0;
            break;
        }
        char buf[256];
        const int n = llama_token_to_piece(g_vocab, id, buf, sizeof(buf), 0, true);
        const std::string piece = n > 0 ? std::string(buf, n) : std::string();
        if (is_stop_piece(piece)) {
            g_n_remaining = 0;
            break;
        }
        g_n_generated++;
        g_n_remaining--;
        batch_set_tokens(&id, 1, g_n_pos);
        g_need_decode = true;

        g_pending += piece;
        const size_t k = utf8_complete_prefix(g_pending);
        g_out = g_pending.substr(0, k);
        g_pending.erase(0, k);
    }
    if (g_out.empty()) {
        return nullptr;
    }
    return g_out.c_str();
}

QUBIT_EXPORT int qubit_n_generated(void) {
    return g_n_generated;
}
