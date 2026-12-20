#!/usr/bin/env python3
"""Repack a Qubit PyTorch-style GGUF for native qubit.cpp inference."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from google.protobuf.message import DecodeError
from sentencepiece import sentencepiece_model_pb2 as sp

sys.path.insert(0, str(Path(__file__).resolve().parent / "gguf-py"))
import gguf  # noqa: E402


def read_tensors(path: Path) -> dict[str, np.ndarray]:
    reader = gguf.GGUFReader(path)
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Expected a little-endian Qubit export")
    tensors = sorted(reader.tensors, key=lambda t: t.data_offset)
    if not tensors or tensors[0].data_offset != reader.data_offset:
        raise ValueError("Missing tensor data or invalid initial offset")
    alignment = int(reader.alignment)

    def padded(n):
        return (n + alignment - 1) // alignment * alignment

    result = {}
    recovered = 0
    for i, t in enumerate(tensors):
        end = tensors[i+1].data_offset if i+1 < len(tensors) else reader.data.nbytes
        span = end - t.data_offset
        shape = tuple(map(int, t.shape[::-1]))
        if not all(shape):
            raise ValueError(f"Empty tensor {t.name}")
        if span == padded(t.n_bytes):
            data = t.data if t.data.dtype.kind in "fi" else gguf.dequantize(t.data, t.tensor_type)
        elif (t.tensor_type.name.startswith(("Q4_", "Q5_", "Q6_", "Q8_"))
              and span == padded(4 * math.prod(shape)) and len(shape) >= 2 and shape[-1] >= 256):
            # Old Qubit exporters passed raw_dtype without packing the F32 payload.
            data = reader.data[t.data_offset:t.data_offset + math.prod(shape)*4].view("<f4").reshape(shape)
            recovered += 1
        else:
            raise ValueError(f"Invalid size for {t.name} ({span} bytes). Re-export as F32.")
        result[t.name] = data
    if recovered:
        print(f"Recovered {recovered} mislabeled raw F32 tensors from legacy Qubit export", file=sys.stderr)
    return result


def add_tokenizer(writer, path, size):
    data = path.read_bytes()
    if data.startswith(b"version https://git-lfs"):
        raise ValueError("The tokenizer is a Git LFS pointer. Fetch the actual .model file first.")
    proto = sp.ModelProto.FromString(data)
    if len(proto.pieces) != size:
        raise ValueError(f"SentencePiece has {len(proto.pieces)} entries, expected {size}. Use the training tokenizer.")
    model_type = {1: "t5", 2: "llama"}.get(proto.trainer_spec.model_type)
    if not model_type:
        raise ValueError("Only SentencePiece Unigram and BPE models are supported")
    writer.add_tokenizer_model(model_type)
    writer.add_token_list([p.piece for p in proto.pieces])
    writer.add_token_types([p.type for p in proto.pieces])
    writer.add_token_scores([p.score for p in proto.pieces])
    norm = proto.normalizer_spec
    writer.add_add_space_prefix(norm.add_dummy_prefix)
    writer.add_remove_extra_whitespaces(norm.remove_extra_whitespaces)
    if model_type == "t5" and norm.precompiled_charsmap:
        writer.add_precompiled_charsmap(norm.precompiled_charsmap)
    for key in ("bos", "eos", "unk", "pad"):
        index = getattr(proto.trainer_spec, key + "_id")
        if index >= size:
            raise ValueError(f"Invalid {key} id")
        if index >= 0:
            getattr(writer, f"add_{key}_token_id")(index)
    # Qubit prompts explicitly start with <bof><s>, in that order.
    special = {p.piece: i for i, p in enumerate(proto.pieces) if p.type in (3, 4)}
    writer.add_add_bos_token(proto.trainer_spec.bos_id >= 0 and "<bof>" not in special)
    if "<eof>" in special:
        writer.add_eot_token_id(special["<eof>"])
    writer.add_add_eos_token(False)


def rotation(w):
    # Rodrigues formula with a continuous limit at zero.
    x, y, z = w.astype(np.float64).T
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    angle = np.linalg.norm(w.astype(np.float64), axis=1)[:, None, None]
    r = np.eye(3) + np.sinc(angle / np.pi)*k + 0.5*np.sinc(angle / (2*np.pi))**2*(k @ k)
    return r.transpose(1, 2, 0).reshape(-1)


def convert(args, destination):
    state = read_tensors(args.source)
    prefix = "base." if "base.token_embedding.weight" in state else ""

    def get(key, shape=None):
        name = prefix + key
        if name not in state:
            raise ValueError(f"Missing Qubit tensor {name}. Expected a NeuroQuantum or Gemma-QBNN export.")
        data = state[name]
        if shape is not None and data.shape != shape:
            raise ValueError(f"{name} has shape {data.shape}, expected {shape}")
        return data

    def scalar(key):
        return float(get(key).item())

    vocab, dim = get("token_embedding.weight").shape
    ctx, _ = get("position_embedding.weight").shape
    hidden, _ = get("transformer_blocks.0.ffn_standard.0.weight").shape
    pattern = re.compile(re.escape(prefix) + r"transformer_blocks\.(\d+)\.")
    layers = {int(match[1]) for name in state if (match := pattern.match(name))}
    if layers != set(range(len(layers))):
        raise ValueError("Non-contiguous transformer blocks")

    legacy = prefix + "transformer_blocks.0.attention.J_attn" in state
    if legacy:
        heads = get("transformer_blocks.0.attention.J_attn").shape[0]
        if args.heads is not None and args.heads != heads:
            raise ValueError("--heads disagrees with J_attn")
        print("Legacy quantum attention: fixing the sinusoidal lambda at its saved phase for KV caching.", file=sys.stderr)
    else:
        heads = args.heads
    if not heads or heads < 1 or dim % heads:
        raise ValueError("Specify the training --heads (must divide embedding width)")
    window = args.window if args.window is not None else (ctx if legacy else 512)
    if window < 1 or not math.isfinite(args.entangle):
        raise ValueError("Invalid attention window or entanglement strength")

    writer = gguf.GGUFWriter(destination, "qubit", use_temp_file=True)
    writer.add_name("Qubit AI " + ("Gemma-QBNN" if prefix else "NeuroQuantum"))
    writer.add_context_length(ctx)
    writer.add_embedding_length(dim)
    writer.add_block_count(len(layers))
    writer.add_feed_forward_length(hidden)
    writer.add_head_count(heads)
    writer.add_head_count_kv(heads)
    writer.add_key_length((2 if legacy else 1) * (dim // heads))
    writer.add_sliding_window(min(ctx, window))
    writer.add_layer_norm_eps(1e-5)
    writer.add_vocab_size(vocab)
    add_tokenizer(writer, args.tokenizer, vocab)

    def put(name, value):
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite values in {name}")
        writer.add_tensor(name, np.ascontiguousarray(value, dtype=np.float32))

    def pair(src, dest, out, width=None):
        put(dest + ".weight", get(src + ".weight", (out, width) if width else (out,)))
        put(dest + ".bias", get(src + ".bias", (out,)))

    def qbnn(src, dest, width, out):
        pair(src + "W", dest + "w", out, width)
        pair(src + "layer_norm", dest + "norm", out)
        lam = scalar(src + "lambda_base")
        phase = scalar(src + "call_count") * 0.2 if legacy and prefix + src + "call_count" in state else 0
        scale = args.entangle * (0.65 + 0.7 / (1 + np.exp(-lam)) + 0.15 * math.sin(phase))
        j = (get(src + "J_source", (out, width)) if prefix + src + "J_source" in state
             else get(src + "J", (width, out)).T)
        put(dest + "j.weight", j.astype(np.float32) * scale)
        if not any(k.startswith((prefix + src + "bloch_", prefix + src + "J_xy_")) for k in state):
            return
        rank = get(src + "bloch_proj.weight").shape[0]
        put(dest + "proj.weight", get(src + "bloch_proj.weight", (rank, width)))
        xy_in = get(src + "J_xy_in", (2, width, rank))
        xy_out = get(src + "J_xy_out", (2, rank, out))
        for i, axis in enumerate("xy"):
            put(dest + axis + "_in.weight", xy_in[i].T)
            put(dest + axis + "_out.weight", xy_out[i].T.astype(np.float32) * scale)
        if prefix + src + "bloch_uv" in state:
            uv = get(src + "bloch_uv", (rank, 2*out))
            bias = get(src + "bloch_uv_bias", (2*out,))
            for i, name in enumerate("ab"):
                put(dest + name + ".weight", uv[:, i::2].T)
                put(dest + name + ".bias", bias[i::2])
            put(dest + "rot.weight", rotation(get(src + "bloch_gate", (out, 3))))
        else:
            pair(src + "bloch_phi", dest + "a", out, rank)
            pair(src + "bloch_kappa", dest + "b", out, rank)

    put("token_embd.weight", get("token_embedding.weight"))
    put("position_embd.weight", get("position_embedding.weight", (ctx, dim)))
    put("output.weight", get("output_head.weight", (vocab, dim)))
    pair("final_norm", "output_norm", dim)
    for i in range(len(layers)):
        src, dest = f"transformer_blocks.{i}.", f"blk.{i}."
        pair(src + "norm1", dest + "attn_norm", dim)
        pair(src + "norm2", dest + "ffn_norm", dim)
        attn = src + ("attention." if legacy else "local_attention.")
        if legacy:
            d = dim // heads
            j = get(attn + "J_attn", (heads, d, d))
            put(dest + "qbnn_attn_j.weight", j.transpose(0, 2, 1) * (math.sqrt(d)*scalar(attn + "lambda_attn")))
        for proj in ("q", "k", "v", "out"):
            name = "output" if proj == "out" else proj
            pair(attn + proj + "_proj", dest + "attn_" + name, dim, dim)
        pair(src + "ffn_standard.0", dest + "ffn_up", hidden, dim)
        pair(src + "ffn_standard.3", dest + "ffn_down", dim, hidden)
        qbnn(src + "ffn_qbnn_layer1.", dest + "qbnn_0_", dim, hidden)
        qbnn(src + "ffn_qbnn_layer2.", dest + "qbnn_1_", hidden, dim)

    if prefix:
        prefix = "qbnn_layer."
        pair("linear", "qbnn_out_linear", dim, dim)
        pair("quantum_corr.theta_proj", "qbnn_out_theta", dim, dim)
        pair("entangle_op.W_entangle", "qbnn_out_entangle", dim, dim)
        pair("G", "qbnn_out_g", dim, dim)
        put("qbnn_out_phase.weight", np.cos(get("entangle_op.phase", (dim,))) * scalar("entangle_op.entangle_strength"))

    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path, help="Training SentencePiece .model")
    parser.add_argument("--heads", type=int, help="Training head count (required for local attention)")
    parser.add_argument("--window", type=int, help="Training attention window (default 512 for local attention)")
    parser.add_argument("--entangle", type=float, default=0.5, help="Training lambda_entangle (default 0.5)")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new GGUF path.")
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            dest = Path(tmp) / "model.gguf"
            convert(args, dest)
            dest.rename(args.output)
    except (ValueError, OSError, NotImplementedError, DecodeError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
