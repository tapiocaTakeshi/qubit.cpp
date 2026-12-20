// Emit six greedy steps of F32 logits for comparison with the PyTorch model.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 2;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 256;
    cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 3;
    }
    const int n = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> ids;
    for (int i = 2; i < argc; ++i) {
        ids.push_back(std::atoi(argv[i]));
    }

    auto * batch = llama_batch_ext_init(ctx);
    llama_pos pos = 0;
    for (int i = 0; i < 6; ++i) {
        llama_batch_ext_clear(batch);
        for (auto id : ids) {
            int idx = llama_batch_ext_add_token(batch, 0, id);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
                return 4;
            }
            ++pos;
        }
        llama_batch_ext_set_output_logits(batch, ids.size() - 1, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            return 5;
        }
        const auto * logits = llama_get_logits_ith(ctx, -1);
        if (!logits || std::fwrite(logits, sizeof(float), n, stdout) != size_t(n)) {
            return 6;
        }
        ids.assign(1, std::max_element(logits, logits + n) - logits);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
