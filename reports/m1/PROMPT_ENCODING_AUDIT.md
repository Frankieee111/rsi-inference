# M1 Prompt Encoding & Tokenizer Alignment Audit — RSI-001

> Date: 2026-12-01 (M1 Phase 3).
> Machine-readable manifest: `baselines/local/tokenizer_manifest.yaml`.
> Test script & frozen results: `baselines/local/tokenizer_tests/test_prompt_encoding.py` and `baselines/local/tokenizer_tests/encoding_reference.json`.

## 1. Summary & Decision

- **Status:** **`ALIGNED_WITH_REFERENCE_ENCODER`** (no `ENCODING_MISMATCH` on the serving path).
- **Serving path:** vLLM is launched with `--tokenizer-mode deepseek_v41` (matching InferenceX `agentic.yaml`). Inspection inside the pinned vLLM container confirmed that `vllm/tokenizers/deepseek_v41.py` (`DeepseekV41Tokenizer`) and `vllm/tokenizers/deepseek_v41_encoding.py` implement the DeepSeek V4.1 prompt encoder natively in Python — adapted directly from `encoding/encoding.py` in `model://deepseek-v4.1-flash-1017` — and **do not depend on a `chat_template.jinja` file on disk**.
- **Client AgentX path:** `agentx-harness==1.0.14` (`--scenario agentx`) sets `endpoint_type="chat"`, `streaming=True`, `use_server_token_count=True`, and `apply_chat_template=False` (matching InferenceX, which does not pass `--apply-chat-template`). It reconstructs Weka trace prompts using `AutoTokenizer.from_pretrained(--tokenizer, trust_remote_code=True)` (which uses the identical `tokenizer.json` / `tokenizer_config.json`) and sends OpenAI `messages` to `/v1/chat/completions`, where vLLM performs server-side DeepSeek V4.1 rendering.
- **No model directory modification:** `model://deepseek-v4.1-flash-1017` remains mounted strictly read-only (`:ro`) and unmodified.

## 2. Comparison of Tokenizer & Template Revisions

| Source | `tokenizer.json` / `tokenizer_config.json` | Chat Template Source | Key Differences |
|---|---|---|---|
| InferenceX Base (`314113f8…`) | Identical (`vocab=129280`, BOS=`0`, EOS=`1`) | `chat_template.jinja` (15,348 B) | Jinja port of `encoding.py`; `effort_map` has `medium=62` |
| Local 1017 Frozen (`1bae0e1…`) | Identical (`vocab=129280`, BOS=`0`, EOS=`1`) | `encoding/encoding.py` (no Jinja file) | Reference Python encoder; `deepseek_v41` in vLLM matches it |
| 1017 Main (`08c8657f…`) | Identical | `chat_template.jinja` (16,722 B) | Adds `thinking` alias, OpenAI `reasoning_effort` (`none`/`minimal`/`medium`/`xhigh`), `content_blocks`; requires `dict` tool arguments in Jinja |

## 3. Frozen Verification Suite Results

Executed `baselines/local/tokenizer_tests/test_prompt_encoding.py` inside the pinned vLLM container (`0 GPU`) comparing:
1. Local `encoding/encoding.py` + `tokenizer.json` (`ref`)
2. vLLM `get_tokenizer(..., tokenizer_mode="deepseek_v41")` (`vllm`)
3. 1017-main `chat_template.jinja` (`08c8657f`)
4. InferenceX base `chat_template.jinja` (`314113f8`)

| Test Case | `ref` tokens | `vllm` tokens | `1017` Jinja | `base` Jinja | `vllm == ref` (str & IDs) | `vllm == 1017` / `base` IDs |
|---|---:|---:|---:|---:|---|---|
| `single_turn_thinking_default` | 37 | 37 | 37 | 37 | **PASS (True)** | **PASS (True)** |
| `single_turn_chat_mode` | 11 | 11 | 11 | 11 | **PASS (True)** | **PASS (True)** |
| `multi_turn_drop_thinking` | 48 | 48 | 48 | 48 | **PASS (True)** | **PASS (True)** |
| `reasoning_effort_max_100` | 39 | 39 | 39 | 39 | **PASS (True)** | **PASS (True)** |
| `tool_call_dsml` | 378 | 378 | 378 | 378 | **PASS (True)** | `False` (see note) |
| `long_context_16k` | 14,430 | 14,430 | 14,430 | 14,430 | **PASS (True)** | **PASS (True)** |
| `agentx_gsm8k_style_chat` | 114 | 114 | 114 | 114 | **PASS (True)** | **PASS (True)** |

**Tool-call note:** On `tool_call_dsml`, `vllm` matches `ref` (`encoding/encoding.py`) **100% identically** (both string and all 378 token IDs), and `1017` Jinja matches `base` Jinja (`378` tokens each). The `vllm vs Jinja` ID difference on `tool_call_dsml` occurs because pure Jinja2 requires `function.arguments` as a `dict` (rejecting standard OpenAI JSON-string arguments) and formats DSML parameter serialization slightly differently from `encoding.py`.

## 4. Special Tokens & Serving Parameters Verified

- **BOS:** `<｜begin▁of▁sentence｜>` (ID `0`)
- **EOS / PAD:** `<｜end▁of▁sentence｜>` (ID `1`)
- **Turn delimiters:** `<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, `<｜latest_reminder｜>`
- **Reasoning delimiters:** `<think>` / `</think>`; default `thinking_mode="thinking"` with `Reasoning Effort: 75 (range 1-100, ...)`
- **DSML tool tags (V4.1 leading space):** `<｜DSML｜ calls>`, `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`
- **Max model length:** `1,048,576` tokens
- **DSpark compatibility:** `config.json` sets `dspark_block_size: 5` (6-token verification block); unaffected by Jinja absence because vLLM tokenizes via `DeepseekV41Tokenizer` and `tokenizer.json`.
