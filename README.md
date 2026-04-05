# FP8 Fast Benchmark

このフォルダは、`vLLM` を使ってローカル LLM の推論速度を比較するための作業ディレクトリです。

主な用途は次の通りです。

- 比較対象モデルのペア定義
- ベンチマーク条件の管理
- `vllm serve` ベースの自動測定
- 結果の保存

## ディレクトリ構成

主要なファイルは以下です。

| パス | 用途 |
|---|---|
| [benchmark_suite.json](/d:/AI/FP8_fast/benchmark_suite.json) | ベンチマーク条件の定義 |
| [model-pair.template.yaml](/d:/AI/FP8_fast/model-pair.template.yaml) | モデルペア定義のテンプレート |
| [model-pair.qwen3-4b-instruct.yaml](/d:/AI/FP8_fast/model-pair.qwen3-4b-instruct.yaml) | Qwen3 4B の比較対象 |
| [model-pair.gemma3-4b-it.yaml](/d:/AI/FP8_fast/model-pair.gemma3-4b-it.yaml) | Gemma 3 4B の比較対象 |
| [scripts/run_blog_benchmark.py](/d:/AI/FP8_fast/scripts/run_blog_benchmark.py) | ベンチ本体 |
| [scripts/run_blog_benchmark.sh](/d:/AI/FP8_fast/scripts/run_blog_benchmark.sh) | WSL 用の実行ラッパー |
| [benchmark_results](/d:/AI/FP8_fast/benchmark_results) | 実行結果の保存先 |

## 実行環境

このリポジトリで実際に使った環境は以下です。

| 項目 | 内容 |
|---|---|
| GPU | `NVIDIA GeForce RTX 4070 12GB` |
| OS | `WSL2 Ubuntu 24.04` |
| Python 仮想環境 | `~/vllm-018/vllm-env` |
| PyTorch | `2.10.0+cu128` |
| vLLM | `0.18.0` |
| transformers | `4.57.6` |

## 実行方法

### 1. WSL の仮想環境を有効化

```bash
cd ~/vllm-018
source vllm-env/bin/activate
```

### 2. Hugging Face のトークンを設定

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
```

### 3. ベンチマークを実行

```bash
cd /mnt/d/AI/FP8_fast
bash scripts/run_blog_benchmark.sh
```

## 結果の保存先

実行結果は以下に保存されます。

```text
/mnt/d/AI/FP8_fast/benchmark_results/<timestamp>/
```

主な出力ファイルは次の通りです。

- `summary.csv`
- `summary.json`
- `requests.jsonl`
- `server_runs.jsonl`
- `manifest.json`
- `logs/`

## 補足

- Python 実行時は、`AGENTS.md` の指示通り `WSL Ubuntu-24.04` 上の `~/vllm-018/vllm-env` を使う前提です。
- `benchmark_suite.json` には複数スイートを置けますが、実際の比較対象は各 `model-pair.*.yaml` で切り替えます。
- 重みの保存先は既定では WSL 側の `~/.cache/huggingface` です。
