# Qubit AI Fox を qubit.cpp で動かす

[Qubit AI](https://github.com/tapiocaTakeshi/Qubit) の NeuroQuantum モデル（Qubit Fox、推論に使うパラメータ約 73M）を
`neuroquantum` アーキテクチャとして qubit.cpp で推論できます。

## 構成

| 項目 | 値 |
| :--- | :--- |
| 埋め込み / FFN 中間 | 544 / 1280 |
| ヘッド / 層 | 8 / 7 |
| 位置埋め込み | 学習済みの絶対位置（最大 1024） |
| Attention | LocalAttention（窓 512、スライディングウィンドウとして実装） |
| FFN | 0.7 × 標準 FFN + 0.3 × QBNN 2 層 |
| トークナイザー | SentencePiece Unigram 32k（UGM として変換、NFKC 正規化つき） |

QBNN 層は次のとおりです（λ_eff は変換時に J に掛け込みます）。

```
s = tanh(h),  h~ = W h + b,  Δ = (λ_eff J s) ⊙ tanh(h~)
Δ ← Δ · min(ρ‖h~‖ / (‖Δ‖ + 1e-6), 1)
out = GELU(LayerNorm(h~ + Δ))
```

λ はチェックポイントに保存されないため、変換時に `--lambda-min/--lambda-max` で与えます。既定値の
`[0, 0.05]` と `ρ = 0.2` は Fox の phase 3 学習時の設定です。3 次元ブロッホニューロン（J_xy）を
持つチェックポイントには、まだ対応していません。

## 変換済みの GGUF を使う

[tapiocaTakeshi/qubit_ai_100m](https://huggingface.co/tapiocaTakeshi/qubit_ai_100m) に Q8_0（80 MB）と F32（293 MB）があります。

```bash
./build/bin/llama-completion -hf tapiocaTakeshi/qubit_ai_100m:Q8_0 \
    -p "<bof><s>人工知能とは、" -n 80 --temp 0.7 --top-k 40 --top-p 0.9 --repeat-penalty 1.2 -no-cnv
```

Q8_0 と F32 の差は小さく、467 トークンでパープレキシティ 5.053 → 5.060、1 位予測の一致率は 99.8% でした。

## 変換と実行

```bash
# 重みとトークナイザー（https://huggingface.co/tapiocaTakeshi/qubit_ai_100m）
huggingface-cli download tapiocaTakeshi/qubit_ai_100m \
    qbnn100m_v2_phase3_jointwj_best.pt neuroq_tokenizer.model --local-dir fox

pip install torch sentencepiece protobuf
python convert_qubit_to_gguf.py fox/qbnn100m_v2_phase3_jointwj_best.pt \
    --tokenizer fox/neuroq_tokenizer.model --outfile fox/qubit-fox-f32.gguf
# 小さくする場合: --outtype f16、または llama-quantize で Q8_0 など

cmake -B build && cmake --build build -j --target llama-completion
./build/bin/llama-completion -m fox/qubit-fox-f32.gguf \
    -p "<bof><s>人工知能とは、" -n 80 --temp 0.7 --top-k 40 --top-p 0.9 --repeat-penalty 1.2 -no-cnv
```

プロンプトは学習時と同じく `<bof><s>` で始めます（BOS は自動で付けません）。`</s>` と `<eof>` で生成を止めます。

## 検証

577 トークン（窓 512 を超える長さ）のプロンプトで、`neuroquantum_layered.NeuroQuantum` と全位置のロジットを
比較しました。

- トークン列: 一致
- ロジットの最大絶対誤差: 0.0042（ロジットの平均絶対値は約 4.0）
- 全位置の argmax: 100% 一致
- 貪欲生成（40 トークン、KV キャッシュ使用）: PyTorch と同じ文字列

## Web アプリから使う

`llama-server` でも Qubit Fox を配信できます。`/completion` に `<bof><s>` から始まるプロンプトを送ります。

```bash
cmake -B build && cmake --build build -j --target llama-server
./build/bin/llama-server -hf tapiocaTakeshi/qubit_ai_100m:Q8_0 --host 127.0.0.1 --port 8080 -c 1024

curl -s localhost:8080/completion -d '{"prompt":"<bof><s>人工知能とは、","n_predict":60,
  "temperature":0.7,"top_k":40,"top_p":0.9,"repeat_penalty":1.2,"stop":["</s>","<eof>"]}'
```

CPU 4 コアでも Q8_0 で数百 tok/s 出ます。ブラウザから使うチャット画面は
[Qubit-ai-web](https://github.com/tapiocaTakeshi/Qubit-ai-web) にあり、`QUBIT_CPP_URL` にこのサーバーの
URL を設定すると、生成中のトークンを順に表示します。

## ブラウザで動かす（WebAssembly）

サーバーを用意せず、ブラウザの中で Qubit Fox を動かすこともできます。ビルド方法と API は
[examples/qubit-wasm](../examples/qubit-wasm/README.md) を参照してください。Qubit-ai-web は `QUBIT_CPP_URL` が
未設定のとき、この方法で Fox を動かします（初回のみモデル約 80 MB をダウンロードし、ブラウザにキャッシュします）。
