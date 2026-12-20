#!/usr/bin/env python3
"""Convert a Qubit AI NeuroQuantum checkpoint (e.g. Qubit Fox) to GGUF.

The Qubit AI checkpoints are plain PyTorch state dicts written by
`neuroquantum_layered.NeuroQuantum` (https://github.com/tapiocaTakeshi/Qubit),
together with a SentencePiece Unigram tokenizer (`neuroq_tokenizer.model`).

Example (Qubit Fox, https://huggingface.co/tapiocaTakeshi/qubit_ai_100m):

    python convert_qubit_to_gguf.py qbnn100m_v2_phase3_jointwj_best.pt \\
        --tokenizer neuroq_tokenizer.model --outfile qubit-fox-f32.gguf

The QBNN entanglement strength lambda is not stored in the checkpoint: it comes from
lambda_min / lambda_max set at run time. The defaults are those used to train the Fox
phase 3 checkpoints (`--lambda-mode warmup --lambda-warmup-target 0.05`, i.e. lambda in
[0, 0.05]). The effective lambda of every QBNN layer is folded into its J tensor.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from enum import IntEnum
from pathlib import Path

import numpy as np
import torch

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402

logger = logging.getLogger("convert_qubit_to_gguf")


class SentencePieceTokenTypes(IntEnum):
    NORMAL = 1
    UNKNOWN = 2
    CONTROL = 3
    USER_DEFINED = 4
    UNUSED = 5
    BYTE = 6


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    # weights_only: never execute pickled code from a downloaded checkpoint
    ck = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(ck, dict) and isinstance(ck.get(key), dict):
            ck = ck[key]
    return {k.removeprefix("module."): v for k, v in ck.items() if isinstance(v, torch.Tensor)}


def write_tokenizer(writer: gguf.GGUFWriter, tokenizer_path: Path, n_vocab: int) -> None:
    from sentencepiece import SentencePieceProcessor
    from sentencepiece import sentencepiece_model_pb2 as sp_model

    proto = sp_model.ModelProto()  # pyright: ignore[reportAttributeAccessIssue]
    proto.ParseFromString(tokenizer_path.read_bytes())
    if proto.trainer_spec.model_type != 1:
        raise ValueError("expected a SentencePiece Unigram model")

    sp = SentencePieceProcessor()
    sp.LoadFromFile(str(tokenizer_path))
    if sp.vocab_size() != n_vocab:
        raise ValueError(f"tokenizer has {sp.vocab_size()} pieces, model has {n_vocab}")

    T = SentencePieceTokenTypes
    tokens, scores, toktypes = [], [], []
    for i, piece in enumerate(proto.pieces):
        tokens.append(piece.piece.encode("utf-8"))
        scores.append(piece.score)
        if sp.IsUnknown(i):
            toktypes.append(T.UNKNOWN)
        elif sp.IsControl(i):
            toktypes.append(T.CONTROL)
        elif sp.IsUnused(i):
            toktypes.append(T.UNUSED)
        elif sp.IsByte(i):
            toktypes.append(T.BYTE)
        elif piece.type == piece.USER_DEFINED:
            toktypes.append(T.USER_DEFINED)  # <USER>, <ASSISTANT>, <SYSTEM>, <bof>, <eof>
        else:
            toktypes.append(T.NORMAL)

    writer.add_tokenizer_model("t5")  # SentencePiece Unigram (UGM)
    writer.add_tokenizer_pre("default")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)
    writer.add_add_space_prefix(proto.normalizer_spec.add_dummy_prefix)
    writer.add_remove_extra_whitespaces(proto.normalizer_spec.remove_extra_whitespaces)
    if proto.normalizer_spec.precompiled_charsmap:
        writer.add_precompiled_charsmap(proto.normalizer_spec.precompiled_charsmap)

    # NeuroQ ids: pad=0 unk=1 <s>=2 </s>=3; documents start with <bof><s>
    writer.add_pad_token_id(sp.pad_id() if sp.pad_id() >= 0 else 0)
    writer.add_unk_token_id(sp.unk_id())
    writer.add_bos_token_id(sp.bos_id())
    writer.add_eos_token_id(sp.eos_id())
    eof = sp.PieceToId("<eof>")
    if eof != sp.unk_id():
        writer.add_eot_token_id(eof)
    # the prompt must start with "<bof><s>", which the user passes as text (parsed as special tokens)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="NeuroQuantum .pt state dict")
    ap.add_argument("--tokenizer", type=Path, required=True, help="SentencePiece .model")
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--outtype", choices=["f32", "f16"], default="f32")
    ap.add_argument("--name", default="Qubit Fox")
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--attention-window", type=int, default=512)
    ap.add_argument("--lambda-min", type=float, default=0.0)
    ap.add_argument("--lambda-max", type=float, default=0.05)
    ap.add_argument("--rho", type=float, default=0.2)
    ap.add_argument("--blend", type=float, default=0.3, help="weight of the QBNN FFN branch")
    ap.add_argument("--norm-eps", type=float, default=1e-5)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    sd = load_state_dict(args.checkpoint)

    if any(".bloch_" in k or ".J_xy_" in k for k in sd):
        raise NotImplementedError("checkpoints with 3D Bloch neurons (J_xy) are not supported yet")

    n_vocab, n_embd = sd["token_embedding.weight"].shape
    n_ctx = sd["position_embedding.weight"].shape[0]
    n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("transformer_blocks."))
    n_ff = sd["transformer_blocks.0.ffn_standard.0.weight"].shape[0]
    logger.info(f"vocab={n_vocab} embd={n_embd} ff={n_ff} layers={n_layer} ctx={n_ctx}")

    arch = gguf.MODEL_ARCH.NEUROQUANTUM
    w = gguf.GGUFWriter(args.outfile, gguf.MODEL_ARCH_NAMES[arch])
    w.add_name(args.name)
    w.add_context_length(n_ctx)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_block_count(n_layer)
    w.add_head_count(args.num_heads)
    w.add_head_count_kv(args.num_heads)
    w.add_layer_norm_eps(args.norm_eps)
    w.add_sliding_window(args.attention_window)
    w.add_float32(f"{w.arch}.qbnn.rho", args.rho)
    w.add_float32(f"{w.arch}.qbnn.blend", args.blend)
    w.add_file_type(gguf.LlamaFileType.ALL_F32 if args.outtype == "f32" else gguf.LlamaFileType.MOSTLY_F16)

    write_tokenizer(w, args.tokenizer, n_vocab)

    def add(name: str, t: torch.Tensor) -> None:
        a = t.detach().to(torch.float32).numpy()
        if args.outtype == "f16" and a.ndim == 2:
            a = a.astype(np.float16)
        w.add_tensor(name, np.ascontiguousarray(a))

    def same(a: str, b: str) -> None:
        if b in sd and not torch.equal(sd[a], sd[b]):
            raise ValueError(f"{a} and {b} differ")

    same("token_embedding.weight", "text_embedding.weight")
    add("token_embd.weight", sd["token_embedding.weight"])
    add("position_embd.weight", sd["position_embedding.weight"])
    add("output_norm.weight", sd["final_norm.weight"])
    add("output_norm.bias", sd["final_norm.bias"])
    add("output.weight", sd["output_head.weight"])

    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    for i in range(n_layer):
        p = f"transformer_blocks.{i}."
        b = f"blk.{i}."
        add(b + "attn_norm.weight", sd[p + "norm1.weight"])
        add(b + "attn_norm.bias",   sd[p + "norm1.bias"])
        for src, dst in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("out_proj", "attn_output")):
            add(b + dst + ".weight", sd[p + f"local_attention.{src}.weight"])
            add(b + dst + ".bias",   sd[p + f"local_attention.{src}.bias"])
        add(b + "ffn_norm.weight", sd[p + "norm2.weight"])
        add(b + "ffn_norm.bias",   sd[p + "norm2.bias"])
        add(b + "ffn_up.weight",   sd[p + "ffn_standard.0.weight"])
        add(b + "ffn_up.bias",     sd[p + "ffn_standard.0.bias"])
        add(b + "ffn_down.weight", sd[p + "ffn_standard.3.weight"])
        add(b + "ffn_down.bias",   sd[p + "ffn_standard.3.bias"])

        for src, dst in (("ffn_qbnn_layer1", "qbnn_up"), ("ffn_qbnn_layer2", "qbnn_down")):
            q = p + src + "."
            if q + "W.weight" in sd:
                same(q + "W.weight", q + "eqbnn_core.linear.weight")
                W, Wb = sd[q + "W.weight"], sd[q + "W.bias"]
            else:
                W, Wb = sd[q + "eqbnn_core.linear.weight"], sd[q + "eqbnn_core.linear.bias"]
            if q + "J_source" in sd:
                same(q + "J_source", q + "eqbnn_core.entangle_op.W_entangle.weight")
                J = sd[q + "J_source"]                      # (out, in)
            elif q + "eqbnn_core.entangle_op.W_entangle.weight" in sd:
                J = sd[q + "eqbnn_core.entangle_op.W_entangle.weight"]
            else:
                J = sd[q + "J"].t()                         # builtin layer stores (in, out)
            lam = args.lambda_min + (args.lambda_max - args.lambda_min) * (
                0.7 * sigmoid(sd[q + "lambda_base"].item()) + 0.15)
            logger.info(f"layer {i} {dst}: lambda_eff={lam:.6f}")
            add(b + dst + ".weight", W)
            add(b + dst + ".bias", Wb)
            add(b + dst + "_j.weight", J * lam)
            add(b + dst + "_norm.weight", sd[q + "layer_norm.weight"])
            add(b + dst + "_norm.bias",   sd[q + "layer_norm.bias"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    logger.info(f"wrote {args.outfile}")


if __name__ == "__main__":
    main()
