"""Compare native prompt and KV-cache logits with the Qubit reference implementation."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("qubit", type=Path, help="Path to a checkout of tapiocaTakeshi/Qubit")
parser.add_argument("logits", type=Path, help="Compiled tests/qubit/logits.cpp")
args = parser.parse_args()
sys.path.insert(0, str(args.qubit.resolve()))
sys.path.insert(0, str(ROOT / "gguf-py"))
from export_gguf import pt_to_gguf  # noqa: E402
from gemma_qbnn import GemmaQBNN  # noqa: E402
from neuroquantum_layered import NeuroQuantum, NeuroQuantumConfig  # noqa: E402

torch.set_num_threads(2)
torch.manual_seed(124)


@torch.inference_mode()
def check(tmp, mode, tokenizer):
    cfg = NeuroQuantumConfig(
        vocab_size=len(tokenizer), embed_dim=64, hidden_dim=256, num_heads=4, num_layers=2,
        max_seq_len=256, attention_window=3, qbnn_bloch=mode != "plain",
        qbnn_bloch_mode="complete" if mode == "complete" else "standard", qbnn_bloch_rank=8,
    )
    model = (GemmaQBNN(cfg) if mode == "gemma" else NeuroQuantum(cfg)).eval()
    for key, param in model.named_parameters():
        if any(s in key for s in ("J_xy_", "bloch_gate", "bloch_uv", "J_source", "bloch_phi", "bloch_kappa")):
            param.normal_(0, 0.18)

    checkpoint = tmp / "weights.pt"
    raw = tmp / "legacy.gguf"
    target = tmp / (mode + ".gguf")
    torch.save(model.state_dict(), checkpoint)
    pt_to_gguf(str(checkpoint), str(raw), "Q4_K_M" if mode == "plain" else "F32")
    cmd = [sys.executable, ROOT / "convert_qubit_to_gguf.py", raw,
           "--tokenizer", tmp / "sp.model", "--window", "3", "-o", target]
    if mode == "plain":
        failed = subprocess.run(cmd, capture_output=True)
        assert failed.returncode and b"--heads" in failed.stderr and not target.exists()
    subprocess.run([*cmd, "--heads", "4"], check=True)
    ids = [tokenizer.piece_to_id("<bof>"), tokenizer.bos_id(), *tokenizer.encode("こんにちは")]
    result = subprocess.run([args.logits.resolve(), target, *map(str, ids)], stdout=subprocess.PIPE, check=True)
    actual = np.frombuffer(result.stdout, np.float32).reshape(6, len(tokenizer))
    expected = []
    for _ in range(6):
        logits = model(torch.tensor([ids]))[0, -1]
        expected.append(logits.numpy())
        ids.append(int(logits.argmax()))
    expected = np.stack(expected)
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
    print(mode, "max absolute error", np.max(np.abs(actual - expected)))


with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["こんにちは 世界", "世界の言葉", "Qubit AI", "今日は晴れです"]),
        model_prefix=str(tmp / "sp"), vocab_size=64, hard_vocab_limit=False,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3, user_defined_symbols=["<bof>", "<eof>"],
    )
    tokenizer = spm.SentencePieceProcessor(model_file=str(tmp / "sp.model"))
    for mode in ("plain", "standard", "complete", "gemma"):
        check(tmp, mode, tokenizer)
