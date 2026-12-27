# tt-muse

[English](README.md) | 日本語

**Tenstorrent Blackhole P150a 1 枚で Muse Glimmer 1.5 30B NVFP4 を動かすベアメタル推論エンジンです。**

`tt-muse` は、TT-Metalium・Python・C/C++ ツールチェーンを使わずに、32 GB の Blackhole P150a 1 枚で **Muse Glimmer 1.5 30B NVFP4** を実行します。デバイス側カーネルはすべて Rust で記述し、[`tt-bare`](https://github.com/yayoimizuha/tt-bare) を使って RV32IM 機械語へコンパイルします。

公式の NVFP4 チェックポイントを読み取り専用 `mmap` で開き、デバイス常駐の **NVFP4 417 行列（計 14,911,064,064 B、入力埋め込み等のホスト側テンソルを除く）** をそのままカードへ読み込みます。事前の再量子化は不要で、展開した重みを VRAM に保持する必要もありません。P150a 1 枚で最大 **1,048,576 トークン**のコンテキスト（Hybrid KV）、**DFlash2 投機デコード**、並列バッチデコード（`B = 2, 4, 8, 16`、`MUSE_PC_DECODE=1` 指定時は `32` も対応）、P150a による単一フレーム画像入力、および OpenAI 互換 HTTP サーバーと簡易 WebUI を利用できます。

現在は x86-64 Linux マシンに搭載した 1 枚の Blackhole P150a を対象としています。

> [!WARNING]
> 実行時には `/dev/tenstorrent/0` を専有する必要があります。`tt-muse` は Tensix タイルのリセットを制御し、L1 SRAM と GDDR6 に直接書き込みます。同じカードを使用している TT-NN や TT-Metalium などのプロセスを終了してから実行してください。起動時に `tt-bare::Device::open()` が全 Tensix・NIU・DRAM ポート・L1・GDDR6 を自動でクリーン初期化するため（約 140 ms）、TT-NN や TT-Metalium 終了後に手動のカードリセットなしで切り替えることができます。

## 構成の概要

- **重みの扱い:** デバイス常駐の NVFP4 417 行列（14,911,064,064 B）を公式チェックポイントから `mmap` で参照し、デバイス上で動的に展開します。事前の再量子化は不要です。
- **KV キャッシュ形式:**
  - **Hybrid（`bfp4` / `hybrid`、単一ストリームの既定）:** Global Attention の 13 層を BFP4、Sliding Window の 39 層を BFP8 で保持し、32 GB カード単体で最大 **1,048,576 トークン**のコンテキストに対応します。
  - **BFP8（`--kv bfp8`、`--batch > 1` の既定）:** 全 52 層を BFP8 で保持します。総 KV 容量は **262,144 トークン**で、並列バッチ実行時は各ストリームに均等分割されます（`prompt_tokens + max_tokens <= 262,144 / B`）。これまでの試験では、単一ストリームの貪欲法による通常デコードにより近い結果を得ています。
- **投機デコード（DFlash2）:** 隣接する `<model_dir>-assistant` ディレクトリ（または `MUSE_ASSISTANT_DIR` / `--assistant DIR`）が存在する場合、既定でネイティブ BFP4 ドラフト・パック共有 KV 検証・`--tree-mode dynamic` による 5 層 DFlash2 を自動有効化します（無効化する場合は `--no-assistant`）。投機デコードは貪欲法と互換のあるサンプリングかつペナルティ未設定・タップ有効時に動作し、条件を満たさない場合は通常デコードへフォールバックします。ホスト側でのプロンプトの N-gram 検索（`MUSE_NGRAM=1`）や、単一ストリーム（B=1）での再検証機能（`--verify-guard` / `--verify-guard-margin`）も利用できます。
- **画像入力（Vision）** は HTTP サーバーと単一ストリームの `--device` モードで P150a を使用します。CLI では `--image PATH` を指定します。画像だけを CPU の FP32 実装で処理する場合は `MUSE_VISION_CPU=1`、テキスト生成も CPU で実行する場合は `--cpu-ref` を指定します。
- **HTTP API と WebUI:** `--serve ADDR` で **OpenAI 互換 API**（`POST /v1/chat/completions`・`POST /v1/completions`・`GET /v1/models`・`GET /v1/models/{id}`）と **Anthropic Messages 互換 API**（`POST /v1/messages`・`POST /v1/messages/count_tokens`）の両方を公開します。SSE ストリーミング、`reasoning_content` / `thinking` ブロック、`tool_calls` / `tool_use`、画像添付、chunked リクエストボディ、プレフィックス KV キャッシュに対応し、`/` の WebUI では Markdown テーブル・LaTeX/KaTeX 数式表示・日本語 IME 変換確定対応・カード型 Function Calling UI・ブラウザ側 PDF テキスト抽出／画像変換アップロード（`PDF.js`）・`IndexedDB` 会話履歴管理を利用できます。**注意:** 認証や TLS は内蔵していないため、ループバック（`127.0.0.1`）で待ち受けるか、認証付きリバースプロキシの背後に配置してください。

## ビルドと実行

### 動作環境

- x86-64 Linux、Tenstorrent Blackhole P150a、Tenstorrent Linux KMD（`2.13.0` で検証）
- `riscv32im-unknown-none-elf` ターゲットを導入済みの Rust ツールチェーン
- 公式の **Muse-Glimmer-1.5-30B-NVFP4** チェックポイント（DFlash2 を使う場合は **Muse-Glimmer-1.5-30B-NVFP4-assistant** も必要）

### ビルドと単体テスト

```sh
rustup target add riscv32im-unknown-none-elf
cargo build --release --locked
cargo test --release --locked
```

ビルドと既定の単体テストには P150a 実機もモデルファイルも不要です。

### モデルディレクトリの指定

モデルディレクトリの優先順位は `--model DIR` → `MUSE_MODEL_DIR` → `./Muse-Glimmer-1.5-30B-NVFP4` です。DFlash2 のアシスタントモデルは `--assistant DIR` → `MUSE_ASSISTANT_DIR` → `<model_dir>-assistant`（`config.json` が存在する場合）の順で自動検出されます。投機デコードを無効にする場合は `--no-assistant`（または `MUSE_ASSISTANT_DIR=0`）を指定してください。

### OpenAI / Anthropic 互換サーバーと WebUI

```sh
./target/release/tt-muse --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 --serve 127.0.0.1:8080
```

これだけで P150a の推奨最適設定（Hybrid 1M KV、Mode B Prefill、8 スナップショット Prefix KV キャッシュ、デバイス上 Vision、および `<model_dir>-assistant` があれば DFlash2 動的ツリー＋ネイティブ BFP4 ドラフト＋パック共有 KV 検証）が既定で有効になります。ブラウザで `http://127.0.0.1:8080/` を開くと、Markdown テーブル・KaTeX 数式表示・日本語 IME 対応入力・Function Calling カード・画像／PDF アップロード（ブラウザ側でのテキスト抽出＆Vision 画像変換）・会話履歴管理（検索・名前変更・Export/Import）を備えた WebUI を利用できます。同一ポートで OpenAI 互換 API（`/v1/chat/completions`, `/v1/completions`, `/v1/models`）と Anthropic Messages 互換 API（`/v1/messages`, `/v1/messages/count_tokens`）の両方に接続できます。

### CLI 実行例

```sh
BIN=./target/release/tt-muse
MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4

# 1. 単一ストリーム推論（既定で P150a 実行・Hybrid 1M KV・Mode B・DFlash2 自動有効）
"$BIN" --model "$MODEL" --chat \
    --prompt 'Write a lock-free ring buffer in Rust.' --max-tokens 256

# 2. 投機デコードなしの通常デコード（Plain B=1）
"$BIN" --model "$MODEL" --no-assistant --chat \
    --prompt 'Explain how a CPU cache works.' --max-tokens 256

# 3. BFP8 KV（短文での FP32 検証は既定で有効）
"$BIN" --model "$MODEL" --kv bfp8 --greedy \
    --tree-mode expected --tree-budget 7 \
    --prompt 'Explain how a CPU cache works.' --max-tokens 128

# 4. 並列バッチデコード（独立ストリーム、BFP8 KV を自動選択）
"$BIN" --model "$MODEL" --batch 4 \
    --prompts 'The capital of France is|日本の首都は|In Rust, a mutable reference allows|SELECT name FROM users WHERE' \
    --max-tokens 32

# 5. デバイスにアクセスせずに VRAM 割り当て計画を確認
"$BIN" --model "$MODEL" --plan-only
```

## Blackhole P150a での実測性能

以下はすべて 1 枚の Blackhole P150a でカードを専有した状態での実測値です。Prefill の電力とスループット内訳は [`docs/prefill.csv`](docs/prefill.csv) およびインタラクティブグラフ [`docs/prefill.html`](docs/prefill.html)（ローカルに保存してブラウザで開いてください。GitHub 上では HTML ソースとして表示されます）で確認できます。

### Prefill（Mode B 既定: Attention HiFi2・MLP LoFi、`MUSE_WIDE=B`）

表中の「追記 4K」は、指定した終了コンテキスト長まで **4,096 トークンを追記**する際の実測値です（0 からのフル Prefill ではありません）。

| コンテキスト長 | Hybrid KV（`bfp4`、最大 1M） | BFP8 KV（`--kv bfp8`、最大 256K） |
| ---: | ---: | ---: |
| 4K（4,096、初回） | 3,844.3 tok/s | 4,016.9 tok/s |
| 16K（16,384、初回） | 3,609.6 tok/s | 3,644.9 tok/s |
| 64K（65,536、追記 4K） | **2,716.5 tok/s** | 2,413.2 tok/s |
| 256K（262,144、追記 4K） | **1,444.8 tok/s** | 1,086.9 tok/s |
| 512K（524,288、追記 4K） | **887.9 tok/s** | — |
| 1M（1,048,576、追記 4K） | **499.2 tok/s**（平均基板電力 275.9 W） | — |

### 単一ストリームデコードと DFlash2 投機デコード

既定ビルドでは、長文パック検証カーネルに固定の基準値を用いた多項式近似による検証（`poly`）を使用します。一致数は `--verify-guard` なしで通常デコード（Plain B=1）の貪欲法出力と比較した値です。

| ワークロード | 通常デコード（B=1） | DFlash2 B=8 / B=16 | 通常デコード（B=1）との貪欲法一致 |
| --- | ---: | ---: | --- |
| 短文（Hybrid 既定） | 28.1 tok/s | **52.2–58.1** / **51.4–64.4 tok/s** | EN/JA/Code/Math で 511 / 512 一致 |
| 短文（`--kv bfp8`、`MUSE_VERIFY_FP32=1`） | 30.7 tok/s | **40.8–62.9** / **39.6–68.6 tok/s** | **1,024 / 1,024** 完全一致 |
| 16K–64K 実際のソースコード（Hybrid） | 25.4–26.1 tok/s | **43.4–60.8** / **51.0–65.4 tok/s** | 再検証ガードなしでは稀に 1 トークン差あり |
| 16K–64K 実際のソースコード（`--kv bfp8`） | 24.9–25.9 tok/s | **45.4–60.8** / **47.3–62.6 tok/s** | 12 条件すべて **768 / 768** 完全一致 |
| 256K 実際のソースコード（Hybrid） | 22.95 tok/s | **67.04** / **70.03 tok/s**（3.05 倍） | **64 / 64** 完全一致 |
| 1M 合成（Hybrid） | 16.73 tok/s | 動的モードでは通常デコードに自動で切り替わります\* | — |

\*1M コンテキストでのネイティブ Hybrid B=8 パネル検証は 88.25 ms/step でした。

### 並列バッチデコード（`--batch 2|4|8|16`、BFP8 KV）

BFP8 の 262,144 トークン容量は各ストリームに均等分割されます（`prompt_tokens + max_tokens <= 262,144 / B`）。

| 本数 | 1 本あたり | 合計スループット |
| ---: | ---: | ---: |
| 2 | 16.07 tok/s | 32.13 tok/s |
| 4 | 9.98 tok/s | 39.92 tok/s |
| 8 | 9.43 tok/s | 75.46 tok/s |
| 16 | 8.83 tok/s | **141.22 tok/s** |

## 主なオプションと環境変数

| オプション / 環境変数 | 内容 |
| --- | --- |
| `--model DIR` / `MUSE_MODEL_DIR` | Muse Glimmer 1.5 30B NVFP4 チェックポイントのパス |
| `--assistant DIR` / `--no-assistant` | DFlash2 投機デコードのモデル指定または無効化（既定で `MUSE_ASSISTANT_DIR` または `<model_dir>-assistant` を自動検出） |
| `--kv bfp4\|hybrid\|bfp8` / `MUSE_KV` | KV 形式を選択（B=1 は `bfp4`/`hybrid`、`--batch > 1` は `bfp8` が既定） |
| `--tree-mode dynamic\|expected\|linear\|chain32` | 投機ツリーの選択方式（既定 `dynamic`）。`--tree-budget`（既定 `15`）は `expected` で `7\|15\|31\|63`、`linear` で `7\|15` を指定 |
| `--verify-guard` / `MUSE_DFLASH_GUARD=1` | 採用候補のトークンを単一ストリーム（B=1）で 1 つずつ再検証し、貪欲法での一致を保証 |
| `--verify-guard-margin GAP` | Top-1/Top-2 ロジット差が `GAP` 未満のトークンだけを B=1 で個別に再検証 |
| `MUSE_WIDE=B\|A\|baseline` | Prefill 精度モード（既定 `B`: Attention HiFi2・MLP LoFi。無効化は `baseline` または `0`） |
| `MUSE_DFLASH_NATIVE`, `MUSE_DFLASH_HEAD` | デバイス上の DFlash2 ドラフト（既定 `1` / `bfp4`。変更は `MUSE_DFLASH_NATIVE=0` や `MUSE_DFLASH_HEAD=bfp8\|host`） |
| `MUSE_VERIFY_PACKED`, `MUSE_SHARE_KV` | `pos >= 2048` でのパック検証と高速 B=8/16 経路の共有プレフィックス Split-KV 検証（いずれも既定 `1`、無効化は `0`） |
| `MUSE_VERIFY_FP32` | BFP8 の短いコンテキストでの共有プレフィックス FP32 検証（B=8 は `pos` 1–128、B=16 は 65–128 の条件付きミラー。既定 `1`、無効化は `0`） |
| `MUSE_NGRAM=1` | ホスト側でのプロンプトの N-gram 検索を DFlash2 と併用（`expected` モード・budget 7/15・常駐ドラフト有効・非プロファイル時に動作。`--verify-guard-margin` 未指定時は全件再検証を有効化） |
| `--trace-perfetto PATH --perfetto-steps N` | 全 120 タイル・600 ハートの Perfetto JSON トレースを記録（[docs/PERFETTO_NOTES.md](docs/PERFETTO_NOTES.md)） |

## 対応範囲と制限事項

- **単一モデル・単一カード:** x86-64 Linux 上の単一 Blackhole P150a で Muse Glimmer 1.5 30B NVFP4 を動かす専用設計です。
- **画像入力（Vision）** は 1 枚あたり結合後 4,096 トークンまで対応します（1 リクエスト内の複数画像や WebUI の PDF 複数ページ／全ページ画像取り込みは順次エンコードされます）。前処理、パッチ埋め込み、初期位置符号化はホストが担当します。[P150a 実装](docs/vision.md) は MXFP8 と NVFP4 の重みをカード上で展開し、全 50 層とアダプターを FP16 入力・FP32 累算で実行します。作業領域をバンク 1～7 に限定し、バンク 0 にあるドラフトモデルの出力層を保護します。
- **投機デコードでの貪欲法一致:** 再検証ガードなしの Hybrid（`bfp4`）はほとんどのトークン位置で通常デコード（B=1）と一致し、`--kv bfp8` は上記試験条件で全件一致しましたが、累算順序や BF16 確率丸めの微小な差により貪欲法で選ばれるトークンが異なる場合があります。厳密な B=1 一致を保証したい場合は `--verify-guard` を使ってください。
- **API の安定性:** バージョン `0.1.0` です。CLI オプション・環境変数・内部構成は今後のリリースで変更される可能性があります。

## ドキュメント

技術ドキュメントの本文は英語で管理しています。

| ドキュメント | 内容 |
| --- | --- |
| [ATTRIBUTIONS.md](ATTRIBUTIONS.md) | 外部リポジトリ・論文・ISA 仕様への謝辞と技術リファレンス |
| [CONTRIBUTING.md](CONTRIBUTING.md) | ホスト側テスト、Clippy、RV32 イメージ監査（`tools/check_images.py`）、実機テスト手順 |
| [docs/vision.md](docs/vision.md) | P150a デバイス上 Vision エンコーダの実行構成・メモリ配置・精度／速度実測 |
| [docs/PERFETTO_NOTES.md](docs/PERFETTO_NOTES.md) | 120 タイル・600 ハートの Perfetto プロファイリング仕様と読み方 |
| [docs/prefill.html](docs/prefill.html) | Prefill スループット・電力内訳のインタラクティブグラフ — ローカルで開いて閲覧（[測定データ CSV](docs/prefill.csv)） |

## ライセンス

[Apache License 2.0](LICENSE) の下で公開しています。
