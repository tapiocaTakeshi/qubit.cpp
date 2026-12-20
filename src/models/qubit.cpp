#include "models.h"

void llama_model_qubit::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    if (!hparams.n_layer() || !hparams.n_ctx_train || !hparams.n_swa || !hparams.n_head() || hparams.n_head() != hparams.n_head_kv() ||
        hparams.n_embd % hparams.n_head() != 0) {
        throw std::runtime_error("invalid Qubit local attention configuration");
    }
    const auto d = hparams.n_embd / hparams.n_head();
    if (hparams.n_embd_head_v() != d || (hparams.n_embd_head_k() != d && hparams.n_embd_head_k() != 2*d)) {
        throw std::runtime_error("invalid Qubit head dimensions");
    }
}

void llama_model_qubit::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    tok_embd      = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    pos_embd      = create_tensor(tn(LLM_TENSOR_POS_EMBD,    "weight"), {n_embd, n_ctx_train}, 0);
    output_norm   = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output_norm_b = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "bias"),   {n_embd}, 0);
    output        = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    auto dense = [&](llm_tensor id, int64_t in, int64_t out, int i = -1, int j = -1) {
        return affine {
            create_tensor(tn(id, "weight", i, j), {in, out}, 0),
            create_tensor(tn(id, "bias",   i, j), {out}, 0),
        };
    };

    blocks.resize(n_layer);
    if (n_embd_head_k == 2*n_embd_head_v) {
        attn_j.resize(n_layer);
    }
    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];
        if (!attn_j.empty()) {
            attn_j[i] = create_tensor(tn(LLM_TENSOR_QBNN_ATTN_J, "weight", i), {n_embd_head_v, n_embd_head_v, n_head}, 0);
        }
        l.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        l.attn_norm_b = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "bias",   i), {n_embd}, 0);
        create_tensor_qkv(l, i, n_embd, n_embd, n_embd, n_embd, 0);
        l.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
        l.wo_b        = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias",   i), {n_embd}, 0);
        l.ffn_norm    = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        l.ffn_norm_b  = create_tensor(tn(LLM_TENSOR_FFN_NORM, "bias",   i), {n_embd}, 0);
        l.ffn_up      = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        l.ffn_up_b    = create_tensor(tn(LLM_TENSOR_FFN_UP,   "bias",   i), {n_ff}, 0);
        l.ffn_down    = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        l.ffn_down_b  = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias",   i), {n_embd}, 0);

        for (int j = 0; j < 2; ++j) {
            auto & q = blocks[i][j];
            const int64_t in  = j == 0 ? n_embd : n_ff;
            const int64_t out = j == 0 ? n_ff : n_embd;
            q.linear = dense(LLM_TENSOR_QBNN_W, in, out, i, j);
            q.j      = create_tensor(tn(LLM_TENSOR_QBNN_J,    "weight", i, j), {in, out}, 0);
            q.norm.w = create_tensor(tn(LLM_TENSOR_QBNN_NORM, "weight", i, j), {out}, 0);
            q.norm.b = create_tensor(tn(LLM_TENSOR_QBNN_NORM, "bias",   i, j), {out}, 0);

            const auto proj = tn(LLM_TENSOR_QBNN_PROJ, "weight", i, j);
            if (const auto * meta = ml.get_tensor_meta(proj.str().c_str())) {
                const int64_t rank = meta->ne[1];
                q.proj  = create_tensor(proj, {in, rank}, 0);
                q.a     = dense(LLM_TENSOR_QBNN_A, rank, out, i, j);
                q.b     = dense(LLM_TENSOR_QBNN_B, rank, out, i, j);
                q.x_in  = create_tensor(tn(LLM_TENSOR_QBNN_X_IN,  "weight", i, j), {in, rank}, 0);
                q.x_out = create_tensor(tn(LLM_TENSOR_QBNN_X_OUT, "weight", i, j), {rank, out}, 0);
                q.y_in  = create_tensor(tn(LLM_TENSOR_QBNN_Y_IN,  "weight", i, j), {in, rank}, 0);
                q.y_out = create_tensor(tn(LLM_TENSOR_QBNN_Y_OUT, "weight", i, j), {rank, out}, 0);
                q.rot   = create_tensor(tn(LLM_TENSOR_QBNN_ROT, "weight", i, j), {out*9}, TENSOR_NOT_REQUIRED);
                if (q.rot && q.rot->type != GGML_TYPE_F32) {
                    throw std::runtime_error("Qubit rotation coefficients must be F32");
                }
            }
        }
    }

    // Gemma-QBNN adds a residual EQBNN layer before the final norm.
    phase = create_tensor(tn(LLM_TENSOR_QBNN_OUT_PHASE, "weight"), {n_embd}, TENSOR_NOT_REQUIRED);
    if (phase) {
        linear   = dense(LLM_TENSOR_QBNN_OUT_LINEAR,   n_embd, n_embd);
        theta    = dense(LLM_TENSOR_QBNN_OUT_THETA,    n_embd, n_embd);
        entangle = dense(LLM_TENSOR_QBNN_OUT_ENTANGLE, n_embd, n_embd);
        g        = dense(LLM_TENSOR_QBNN_OUT_G,        n_embd, n_embd);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qubit::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params, *this);
}

ggml_tensor * llama_model_qubit::graph::apply(const affine & op, ggml_tensor * x) {
    return ggml_add(ctx0, build_lora_mm(op.w, x), op.b);
}

ggml_tensor * llama_model_qubit::graph::build_qbnn(const qbnn & q, ggml_tensor * x, int il) {
    auto mul = [&](ggml_tensor * a, ggml_tensor * b) { return ggml_mul(ctx0, a, b); };
    auto add = [&](ggml_tensor * a, ggml_tensor * b) { return ggml_add(ctx0, a, b); };
    auto norm = [&](ggml_tensor * a) { return ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, a))); };

    auto * h = apply(q.linear, x);
    auto * s = ggml_tanh(ctx0, x);
    auto * z = ggml_tanh(ctx0, h);
    auto * fz = build_lora_mm(q.j, s);
    ggml_tensor * delta;
    if (q.proj) {
        auto * projected = build_lora_mm(q.proj, x);
        auto * a = apply(q.a, projected);
        auto * b = apply(q.b, projected);
        auto * fx = build_lora_mm(q.x_out, build_lora_mm(q.x_in, s));
        auto * fy = build_lora_mm(q.y_out, build_lora_mm(q.y_in, s));
        if (q.rot) {
            // Rotate (u,v,1) per output channel before the field dot product.
            auto coord = [&](int row) {
                auto coefficient = [&](int col) {
                    const int64_t d = h->ne[0];
                    return ggml_view_1d(ctx0, q.rot, d, (3*row + col)*d*sizeof(float));
                };
                return add(add(mul(a, coefficient(0)), mul(b, coefficient(1))), coefficient(2));
            };
            auto * length = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, add(ggml_sqr(ctx0, a), ggml_sqr(ctx0, b)), 1, 1));
            auto * dot = add(add(mul(fx, coord(0)), mul(fy, coord(1))), mul(fz, coord(2)));
            delta = mul(dot, ggml_div(ctx0, z, length));
        } else {
            auto * t = ggml_exp(ctx0, ggml_neg(ctx0, ggml_abs(ctx0, h)));
            auto * eta = ggml_div(ctx0, ggml_scale(ctx0, t, 2), ggml_scale_bias(ctx0, ggml_sqr(ctx0, t), 1, 1));
            auto * radial = mul(eta, ggml_sigmoid(ctx0, b));
            auto * xy = add(mul(fx, ggml_cos(ctx0, a)), mul(fy, ggml_sin(ctx0, a)));
            delta = add(mul(fz, z), mul(radial, xy));
        }
    } else {
        delta = mul(fz, z);
    }
    if (hparams.n_embd_head_k() != hparams.n_embd_head_v()) {
        // The original quantum attention model predates correction clipping.
        return ggml_gelu_erf(ctx0, build_norm(add(h, delta), q.norm.w, q.norm.b, LLM_NORM, il));
    }
    // The converter folds lambda_eff into the three field projections.
    auto * ratio = ggml_div(ctx0, ggml_scale(ctx0, norm(h), 0.2f), ggml_scale_bias(ctx0, norm(delta), 1, 1e-6f));
    auto * corrected = add(h, mul(delta, ggml_clamp(ctx0, ratio, 0, 1)));
    return ggml_gelu_erf(ctx0, build_norm(corrected, q.norm.w, q.norm.b, LLM_NORM, il));
}

llama_model_qubit::graph::graph(const llm_graph_params & params, const llama_model_qubit & qubit) : llm_graph_context(params) {
    auto * tok = build_inp_embd(model.tok_embd);
    // Training clamps absolute positions to the last learned row.
    auto * positions = ggml_cast(ctx0, build_inp_pos(), GGML_TYPE_F32);
    positions = ggml_clamp(ctx0, positions, 0, float(hparams.n_ctx_train - 1));
    auto * pos = ggml_get_rows(ctx0, model.pos_embd, ggml_cast(ctx0, positions, GGML_TYPE_I32));
    auto * x = ggml_add(ctx0, tok, pos);
    auto * attn = build_attn_inp_kv_iswa();
    auto * ids = build_inp_out_ids();
    const int64_t d = hparams.n_embd_head_v();

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * pre = build_norm(x, l.attn_norm, l.attn_norm_b, LLM_NORM, il);
        auto [q, k, v] = build_qkv(l, pre, d, n_head, n_head_kv, il);
        if (!qubit.attn_j.empty()) {
            // Append the bilinear attention correction to Q and K so the KV cache retains both terms.
            auto * tq = ggml_tanh(ctx0, ggml_cont(ctx0, q));
            auto * tk = ggml_tanh(ctx0, ggml_cont(ctx0, k));
            tq = ggml_cont(ctx0, ggml_permute(ctx0, tq, 0, 2, 1, 3));
            auto * extra = ggml_mul_mat(ctx0, qubit.attn_j[il], tq);
            extra = ggml_cont(ctx0, ggml_permute(ctx0, extra, 0, 2, 1, 3));
            q = ggml_concat(ctx0, q, extra, 0);
            k = ggml_concat(ctx0, k, tk, 0);
        }
        auto * y = build_attn(attn, l.wo, l.wo_b, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(d)), il);
        if (il == n_layer - 1 && ids) {
            x = ggml_get_rows(ctx0, x, ids);
            y = ggml_get_rows(ctx0, y, ids);
        }
        x = ggml_add(ctx0, x, y);
        auto * f = build_norm(x, l.ffn_norm, l.ffn_norm_b, LLM_NORM, il);
        auto * up = apply({l.ffn_up, l.ffn_up_b}, f);
        auto * down = apply({l.ffn_down, l.ffn_down_b}, ggml_gelu_erf(ctx0, up));
        auto * ext = build_qbnn(qubit.blocks[il][0], f, il);
        ext = build_qbnn(qubit.blocks[il][1], ext, il);
        auto * mix = ggml_add(ctx0, ggml_scale(ctx0, down, 0.7f), ggml_scale(ctx0, ext, 0.3f));
        x = build_cvec(ggml_add(ctx0, x, mix), il);
        cb(x, "l_out", il);
    }

    if (qubit.phase) {
        auto * h = apply(qubit.linear, x);
        auto * corr = ggml_cos(ctx0, ggml_scale(ctx0, ggml_sigmoid(ctx0, apply(qubit.theta, h)), 3.14159265f));
        auto * e = ggml_mul(ctx0, corr, ggml_tanh(ctx0, apply(qubit.entangle, x)));
        auto * g = apply(qubit.g, ggml_mul(ctx0, e, qubit.phase));
        x = ggml_add(ctx0, x, ggml_tanh(ctx0, ggml_add(ctx0, h, g)));
    }
    res->t_embd = build_norm(x, model.output_norm, model.output_norm_b, LLM_NORM, -1);
    res->t_logits = build_lora_mm(model.output, res->t_embd);
    cb(res->t_logits, "result_output", -1);
}
