# AgentKV Selector LongMemEval MRE

This is a minimal, GitHub-ready snapshot for aligning AgentKV selector ideas with an inference engine. It keeps only the LongMemEval selector sweep path and removes local machine defaults, `.env` usage, remote hosts, SSH keys, model files, and large cached results.

## What This Contains

- `run_selector_sweep.py`: LongMemEval sweep runner with physical selected-block rendering during generation.
- `judge_deepseek.py`: optional DeepSeek semantic judge. It reads API keys only from environment variables.
- `agentkv_selector_mre/longmem_data.py`: small LongMemEval-style reader, memory-page builder, answer extraction, and token-F1 scoring.
- `examples/toy_longmemeval.jsonl`: tiny format smoke sample.
- `requirements.txt`: runtime dependencies.

There is intentionally no root-level `selectors.py`. The selector code lives in `run_selector_sweep.py` and package helpers live under `agentkv_selector_mre/`, so it will not shadow Python's standard-library `selectors` module.

## Selector Meaning

Here, retrieval/selector means memory block/page-level selection. It does not select answer text and does not use ground-truth answers.

`block` is not a fixed token chunk. In this experiment it is a dynamic page/turn-level memory unit built from LongMemEval sessions via `--turns-per-block` and optional `--max-entry-chars`.

The x-axis saving is:

```text
actual_saving = 1 - kept_memory_tokens / total_memory_tokens
```

The target budget is requested by `--savings`; the logged `actual_saving` can differ because whole memory pages/blocks are selected.

## Main Methods

- `meank_full`, `meank_linear`, `meank_all`: MeanK selector. It scores memory pages by comparing query-side Q summaries with page/block K summaries.
- `exactmass_v3`: ExactMass selector. It scores candidate memory pages by query-to-block token QK attention mass.
- `meank_exactmass_v4`: MeanK first recalls a candidate pool, then ExactMass refines scores inside that pool.
- `meank_exactmass_v4_fuse`: V4 rank fusion. MeanK is the stable recall signal; ExactMass adjusts rank inside the recalled pool.
- `random`, `lexical`, `small_probe`: lightweight baselines.

Selector scores are mathematical scores from model signals or lexical overlap. They do not use answers and do not use DeepSeek judge.

## Physical Drop During Generation

Generation renders only selected blocks into the prompt. It does not keep all blocks and set `attention_mask=0`.

Rows record:

- `target_saving`
- `actual_saving`
- `prompt_tokens`
- `selected_page_ids`
- `selected_token_ranges`
- `selected_page_token_counts`
- `total_memory_tokens`
- `kept_memory_tokens`

## Evaluation Notes

Current status from the private experiment log:

- n=12 sanity check exists.
- DeepSeek third-party judge is used only after generation for final semantic correctness evaluation.
- V4-fuse was best on the small 80% saving sanity slice.
- Old Attention/Progressive controls had a mask-zero implementation that did not physically save KV memory; those controls are being fixed to physically drop masked blocks.

This repo does not include API keys, `.env`, remote IPs, usernames, SSH keys, local absolute paths, model weights, or large result caches.

## DeepSeek Judge

DeepSeek judge is optional and runs after generation. It evaluates whether the model output is semantically correct; it is not used by selector scoring or block selection.

The script uses DeepSeek's OpenAI-compatible chat completions endpoint. The default base URL is `https://api.deepseek.com` and the default model is `deepseek-chat`. See DeepSeek's API docs: <https://api-docs.deepseek.com/>.

Do not put API keys in code or committed config files. Set the key in your shell:

```bash
export DEEPSEEK_API_KEY="sk-..."
```

Dry-run prompt inspection without calling the API:

```bash
python judge_deepseek.py \
  --rows-file results/selector_sanity_n12/qwen35_topk_rows.csv \
  --output-dir results/deepseek_judge_dryrun \
  --dry-run
```

Actual judge run:

```bash
python judge_deepseek.py \
  --rows-file results/selector_sanity_n12/qwen35_topk_rows.csv \
  --output-dir results/deepseek_judge_n12 \
  --model deepseek-chat \
  --base-url https://api.deepseek.com
```

If your rows do not contain `question`/`category`, pass the LongMemEval reference file:

```bash
python judge_deepseek.py \
  --rows-file results/selector_sanity_n12/qwen35_topk_rows.csv \
  --ref-file <LONGMEMEVAL_JSON_OR_JSONL> \
  --output-dir results/deepseek_judge_n12
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`gptqmodel` is optional unless you load a local GPTQ checkpoint containing `quantize_config.json`.

## Smoke Commands

Import/compile smoke:

```bash
python -m py_compile run_selector_sweep.py judge_deepseek.py agentkv_selector_mre/longmem_data.py
```

Tiny end-to-end smoke with non-QK baselines:

```bash
python run_selector_sweep.py \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --dataset-file examples/toy_longmemeval.jsonl \
  --methods random,lexical \
  --savings 0.5 \
  --max-samples 1 \
  --max-new-tokens 8 \
  --max-prompt-tokens 4096 \
  --out-dir results/smoke
```

Selector sweep template:

```bash
python run_selector_sweep.py \
  --model-id <HF_MODEL_ID_OR_LOCAL_MODEL_DIR> \
  --dataset-file <LONGMEMEVAL_JSON_OR_JSONL> \
  --methods meank_all,exactmass_v3,meank_exactmass_v4_fuse \
  --savings 0.5,0.6,0.7,0.8 \
  --max-samples 12 \
  --turns-per-block 1 \
  --max-new-tokens 128 \
  --max-prompt-tokens 131072 \
  --max-signal-segment-tokens 0 \
  --exact-layer-policy last2 \
  --out-dir results/selector_sanity_n12
```

## Push To GitHub

After creating a blank GitHub repository and adding your WSL SSH public key to GitHub:

```bash
cd <THIS_REPO_DIR>
git init
git add .
git commit -m "Initial AgentKV selector LongMemEval MRE"
git branch -M main
git remote add origin git@github.com:<YOUR_GITHUB_USER>/<YOUR_REPO>.git
git push -u origin main
```
