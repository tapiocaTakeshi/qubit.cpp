# Qubit AI を GGUF で実行する

このフォークは `general.architecture = qubit` の GGUF を読み込みます。変換済みのファイルには語彙とモデル設定が入っているので、推論に Python や別のトークナイザーは不要です。

## CPU で実行する

リポジトリのルートで実行します。macOS で CPU のみを使う場合は最初のコマンドに `-DGGML_METAL=OFF` を加えます。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build --target llama-completion llama-quantize -j 4
./build/bin/llama-completion -m Qubit-NeuroQ-Q4_K_M.gguf -ngl 0 -c 512 -n 32 --temp 0 -p '<bof><s>こんにちは'
```

この例は NeuroQ の学習時の開始記号を使います。別のモデルでは学習時のプロンプト形式を確認してください。コンテキスト長は学習時の位置埋め込みの行数以内にしてください。

## 旧 GGUF を一度だけ変換する

[Qubit](https://github.com/tapiocaTakeshi/Qubit) の `export_gguf.py` などが保存した PyTorch 形式のテンソル名を変換します。元ファイルのアーキテクチャ欄が llama や gemma でも、実際の重みから NeuroQuantum と Gemma-QBNN を識別します。標準の Llama や Gemma、単体の EQBNN、独自の 1〜3 bit パック形式はこの変換の対象外です。

Python 3.10 以降と、学習時に使った SentencePiece の `.model` ファイルが必要です。語彙数が同じでも ID の並びが違うと出力が変わります。Git LFS のポインターを渡すと変換できません。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ./gguf-py sentencepiece protobuf
python convert_qubit_to_gguf.py original.gguf --tokenizer neuroq_tokenizer.model --heads 8 -o Qubit-NeuroQ-F32.gguf
./build/bin/llama-quantize Qubit-NeuroQ-F32.gguf Qubit-NeuroQ-Q4_K_M.gguf Q4_K_M
```

- `--heads 8` は `neuroq_checkpoint.pt` の例です。Local Attention 版は学習時の `num_heads` を指定してください。旧版では `J_attn` から取得します。
- `--window` は Local Attention 版で既定値 512、旧版では全長です。`--entangle` は `lambda_entangle`（既定値 0.5）に合わせます。
- 旧エクスポーターが量子化型を記録しながら F32 を書いた場合、テンソルごとのバイト数を確認して F32 として読みます。変換後は F32 です。配布用の量子化には上記の `llama-quantize` を使います。
- 旧版の `attention.J_attn` は Q と K に補正成分を追加して計算します。過去のキーを再利用できるように、呼び出し回数で変化していた係数を保存時の位相に固定します。このため、毎回位相を変える旧 Python 実装とは連続生成の結果が変わり得ます。
- 変換後の GGUF にはこのフォークの実行環境が必要です。一般の GGUF リーダーでの推論には、同じアーキテクチャの実装が必要です。

## 数値テスト

Linux と macOS の共有ライブラリビルド向けです。上記の Python 環境に CPU 版 PyTorch を用意し、隣のディレクトリに Qubit のソース（検証時は `01b9054`）を置きます。

```sh
c++ -std=c++17 -Iinclude -Iggml/include tests/qubit/logits.cpp -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lllama -o build/qubit-logits
python tests/qubit/parity.py ../Qubit build/qubit-logits
```

テストは小さなモデルを一時生成し、通常の QBNN、標準・完全ブロッホ表現、Gemma-QBNN の4構成を確認します。3トークンの注意窓をまたいで、プロンプト処理と KV キャッシュを使った生成の計6ステップで全語彙のロジットと選択 ID を PyTorch と比較します。
