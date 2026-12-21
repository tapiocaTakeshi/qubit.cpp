# qubit-wasm: Qubit Fox をブラウザで動かす

qubit.cpp を WebAssembly にビルドし、Qubit Fox（`neuroquantum`）をサーバーなしでブラウザ内で動かします。
[Qubit-ai-web](https://github.com/tapiocaTakeshi/Qubit-ai-web) はこのビルドを Web Worker で使っています。

## ビルド

[emscripten](https://emscripten.org/docs/getting_started/downloads.html) を入れてから実行します。

```bash
./examples/qubit-wasm/build.sh
# -> build-wasm/bin/qubit-wasm.mjs（ES モジュール）と qubit-wasm.wasm（約 3.4 MB）
```

- 32 ビットメモリ（`LLAMA_WASM_MEM64=OFF`）でビルドするため、Safari を含む主要ブラウザで動きます。
- スレッドは使いません（SharedArrayBuffer や COOP/COEP ヘッダーは不要です）。WASM SIMD を使います。

## API

| 関数 | 説明 |
| :--- | :--- |
| `qubit_load(path, n_ctx)` | Emscripten の仮想ファイルシステム上の GGUF を読み込みます。成功で 0 |
| `qubit_start(text, n_predict, temp, seed)` | プロンプトを評価します。戻り値はプロンプトのトークン数（失敗時は負） |
| `qubit_next()` | 次のテキスト（UTF-8 の文字単位で区切ったもの）を返します。終了時は NULL |
| `qubit_n_generated()` | 今回の生成で作ったトークン数 |

サンプリングは `llama-server` の `--repeat-penalty 1.2 --top-k 40 --top-p 0.9` と同じ順序・設定です。
`temp` が 0 以下なら貪欲生成です。BOS は付けず、`<bof><s>` などの制御トークンはテキストから解釈します。
`</s>`、`<eof>`、EOG トークンで止まります。

```js
import createQubit from "./qubit-wasm.mjs";
const m = await createQubit();
m.FS.writeFile("/model.gguf", new Uint8Array(await (await fetch(MODEL_URL)).arrayBuffer()));
m.ccall("qubit_load", "number", ["string", "number"], ["/model.gguf", 1024]);
m.ccall("qubit_start", "number", ["string", "number", "number", "number"], ["<bof><s>人工知能とは、", 80, 0.7, 42]);
const next = m.cwrap("qubit_next", "number", []);
for (let p; (p = next()); ) console.log(m.UTF8ToString(p));
```

## 確認結果

Q8_0 の GGUF で、貪欲生成（60 トークン）の出力がネイティブの `llama-server` と同じ文字列になることを確認しました。
速度は 1 スレッドで、Node.js では約 27 tok/s、Chromium では約 21 tok/s でした。
