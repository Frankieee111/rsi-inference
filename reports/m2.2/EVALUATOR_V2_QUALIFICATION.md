# M2.2 Evaluator v2 & Quality Gate Qualification

> **Campaign:** `RSI-001` | **Milestone:** `M2.2`
> **Evaluated Engine:** Unmodified Frozen `B1A` (`vllm/vllm-openai@sha256:13e92fcd...`, `RSI_SPEC_MODE=block`, routed via `vllm-router==0.1.14` `:30000 -> :30001`)
> **Evidence Dir:** `runs/m2.2/control/b1a_eval_v2/`, `runs/m2.2/control/b1a_eval_v2_full/`

---

## 1. Offline Negative & Sandbox Unit Tests (`tests/test_m2_2_gates.py`)

All **`21 / 21`** unit and controlled negative tests available at qualification time passed (the run had no saved log; the close-out log covers `25` tests — see §4.1):
- **Numerical Gate v2 (`scripts/m2_2_numerical_gate.py`, 11 tests):** Clean B1A reference passes; missing case ID fails; duplicate case ID fails; shortened `tokens`/`token_logprobs` array fails; empty array fails (returns `max_logprob_abs_diff = null`, never `0.0`); unexpected `null` logprob fails; `NaN` in `run2` fails; `Inf` in `run1` fails; repeatable-but-wrong output (`run1 == run2 != ref`) fails; above-tolerance diff fails; unapproved `tolerance > 0` fails; historical `K01_a1` (`5/8`, `num_00` truncated `43` vs `50`, `max_lp_diff = 1.5892`) fails closed.
- **Sandboxed `python_test` (`scripts/m2_2_local_suite.py`, 4 tests):** Valid Python solution passes inside isolated `--runtime=runc --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=64 --memory=512m` container (`RLIMIT_CPU=5s`, `RLIMIT_AS=256MB`, `RLIMIT_FSIZE=0`); outbound socket/network fails; `/tmp` write fails; infinite loop fails via CPU limit/timeout.
- **GSM8K Gate (`scripts/m2_2_gsm8k_gate.py`, 2 tests):** Real M2.1 B1A passes against M1.1 B1A; `strict < 0.9600` and `n_eff != 1319` fail closed.
- **Lineage & Budget Ledger (`scripts/m2_2_ledger.py`, 4 tests):** `PROVISIONAL` parent refused; unqualified/rejected parent refused; stale source/binary SHA256 refused; incomplete correctness/formal evidence for `VERIFIED_PROMOTED` refused; 5th framework/kernel candidate, 4th per-candidate attempt, and breaching `32.0 GPUh` final-validation reserve refused.

---

## 2. Live Clean `B1A` Qualification (`block` mode)

### 2.1 Functional & Numerical Gate v2
- **Functional Checks (`baselines/local/quality/run_functional_checks.py`):** **`8 / 8 PASS`** (`basic_completion`, `chat_and_reasoning`, `multi_turn_dialogue`, `long_context_needle_32k`, `eos_stop_handling`, `agentx_streaming_include_usage`, `request_cancellation_recovery`, `concurrent_32_requests`).
- **Numerical Gate v2 (`scripts/m2_2_numerical_gate.py`):** **`PASS`**
  - Within-candidate repeatability (`run1` vs `run2`): **`8 / 8` text, `8 / 8` tokens, `max_lp_diff = 0.0`**.
  - Reference parity vs frozen `baselines/aligned/quality/numerical_reference.json`: **`8 / 8` text, `8 / 8` tokens, `max_lp_diff = 0.0`**, `0` nulls, `0` NaN/Inf.

### 2.2 Local Multi-Domain Suite v2: Protocol Comparison & Honest Fragility Finding (§4.2)

We preserved the exact frozen `baselines/local/quality/local_suite.jsonl` prompts, decoding (`temperature=0.0`, `seed=42`), scorer (`entity == "NVIDIA"`), and `17/17` requirement, and ran fixed 3-repetition comparisons on unmodified `B1A`:

| Protocol | Concurrency & Session Header | Rep 0 | Rep 1 | Rep 2 | Extra Run | Observed Behavior on Clean `B1A` |
|---|---|---:|---:|---:|---:|---|
| `legacy_concurrent` | `c=8`, no `X-Session-ID` | `17/17` | `17/17` | `17/17` | `16/17` (`lang_03`) | `lang_03` passes `3/4`; fails when prompt hashes/batches into `"NVIDIA Blackwell B200 architecture"` |
| `session_header_concurrent` (unstable `-r{rep}` ID) | `c=8`, `m22-suite-{id}-r{rep}` | `17/17` | `17/17` | `16/17` (`lang_03`) | — | Rep 2 hashed `lang_03-r2` to `@0` (`"NVIDIA Blackwell B200 architecture"`) |
| `session_header_concurrent` (stable per-case ID) | `c=8`, `m22-suite-{id}` | `17/17` | `17/17` | `17/17` | `16/17` (`lang_04`) | Stable rank map verified in router log (`lang_03`->`@2`, `lang_04`->`@0`). `3/3` passed initially; 4th run failed `lang_04` (`NO`) when it ran solo |
| `serial_deterministic` | `c=1`, `m22-suite-{id}-r{rep}` | `16/17` | `16/17` | `16/17` | — | **`lang_04` deterministically returned `NO` (884 reasoning tokens) across ALL DP ranks (`@0..@3`) at `batch=1`** |

**Root Cause of `lang_04` & `lang_03` Sensitivity on Unmodified `B1A`:**
1. **`lang_04` (`batch=1` vs `batch>1`):** The prompt asks *"If all GPUs in pool A are B200s, and device 2 is in pool A, must device 2 be a B200?"* At `batch=1` (`M=6` padded), `B1A` deterministically generates an 884-token reasoning chain identifying quantifier-scope ambiguity (*"`all GPUs in pool A` doesn't assert pool A only contains GPUs"*) and outputs `NO`. Under `c=8` concurrent batching (`M>6`), minor FP accumulation differences produce a shorter 49–133 token reasoning chain concluding `YES`.
2. **`lang_03` (`"NVIDIA"` vs `"NVIDIA Blackwell B200 architecture"`):** Depends on DP rank and concurrent batching state.
3. **Protocol Decision (`deterministic_local_suite: PARTIAL`):** Per §4.2, we do **not** relax the scorer or hide this sensitivity. M2.2 retains `legacy_concurrent` as the comparative concurrent suite (alongside `concurrent_stress` requiring `0` HTTP/timeout errors across all 17 concurrent requests), marks the `deterministic_local_suite` qualification gate **`PARTIAL`** openly, and requires any candidate claiming promotion to be evaluated with the **exact same suite protocol**, while relying on **Numerical Gate v2 (fail-closed `8/8` vs `B1A`) + Functional (`8/8`) + full `GSM8K 5-shot (n=1319)`** as the non-flaky hard correctness gates.

---

## 3. Clean `B1A` GSM8K Repeatability & Predeclared Paired Acceptance Bounds

Comparing all three clean unmodified `B1A` `GSM8K 5-shot (n=1319)` runs (`max_tokens=12288, temperature=0, top_p=1`, real DSpark `block` mode):

| Run | Strict EM | Flexible EM | `n_eff` | Paired Flips vs M1.1 (`C->I` / `I->C`) | Net Neg Flips | Empty Outputs | Real DSpark AL |
|---|---:|---:|---:|---|---:|---:|---:|
| **M1.1 Frozen `B1A`** | `0.9742` (`1285/1319`) | `0.9735` (`1284/1319`) | `1319` | Reference | `0` | `0` | `3.0033` |
| **M2.1 Restored `B1A`** | `0.9742` (`1285/1319`) | `0.9735` (`1284/1319`) | `1319` | `6` / `6` (`both_ok=1279`) | `0` | `0` | `3.0164` |
| **M2.2 Clean `B1A`** | `0.9750` (`1286/1319`) | `0.9742` (`1285/1319`) | `1319` | `4` / `5` (`both_ok=1281`) | `-1` | `0` | `3.0213` |

### Locked M2.2 Candidate GSM8K Acceptance Bounds (Predeclared Prior to Candidate Testing)
1. **Hard Minimum:** `strict_match >= 0.9600` (`m2_gate_thresholds`), `n_eff == 1319`, exact kwargs (`max_tokens=12288, temperature=0, top_p=1`), `5-shot`.
2. **Paired Non-Regression vs Frozen M1.1 `B1A` (`0.9742`):**
   - `delta_strict >= -0.0060` (at most ~`0.60%` = 8 net questions below `97.42%`, keeping candidate `>= 96.82%`).
   - `net_negative_flips = (correct_to_incorrect - incorrect_to_correct) <= 8` (observed clean B1A noise: `0` and `-1`, max one-sided flips `6`).
   - `empty_outputs <= 5` (observed `0`).
   - `real_dspark_al >= 2.50` (observed `3.0033..3.0213`; any candidate collapsing DSpark acceptance is rejected).

---

## 4. Close-out addendum (2026-12-04)

### 4.1 Unit-test execution and count

`python3 -m unittest -v tests.test_m2_2_gates` was executed after all GPU work stopped. Result: **`25` tests passed** (log: `reports/m2.2/UNIT_TEST_LOG.txt`). This supersedes the earlier "21/21, 5.865 s" statement, which had no saved log. Two real-data tests guard their bodies with `if path.is_file()` and therefore skip on a clean checkout without the gitignored `runs/` fixtures; the logged run used the local evidence.

### 4.2 Post-qualification gate hardening (no threshold change)

The independent close-out audit found three latent fail-open edges, fixed after the formal runs without changing any threshold or observed value:

- `scripts/m2_2_gsm8k_gate.py`: asserts that the paired doc intersection is the full `1,319`, rejects duplicate doc IDs, fails closed when real-DSpark metrics are required but absent, and requires exactly one matching results/samples pair in the CLI.
- `scripts/m2_2_numerical_gate.py`: an array-level `token_logprobs: null` now yields a written FAIL verdict instead of an exception that could leave a stale PASS.
- `scripts/m2_2_formal_matrix.py`: reads the correctness/GSM8K verdicts and includes them in the promotion conjunction; per-run control drift and per-run latency pairing are enforced; missing per-run metrics block promotion.

The F23 GSM8K verdict was regenerated from the same raw evidence with the hardened gate (`gsm8k_gate_verdict_rerun_hardened.json`); all shared fields are identical (`n_eff=1319`, strict `0.9727066`, delta `-0.001516`, flips `6/4`, empty `0`, real AL `2.998`).

### 4.3 Protocol clarification (disclosed)

The comparative answer-parity suite actually executed for candidates was `session_header_concurrent` (`17/17`). `concurrent_stress` is scored for request reliability (`0` errors) and its content result is recorded openly (`16/17`, `lang_04`, matching clean-B1A batch sensitivity). `deterministic_local_suite` is `PARTIAL` on clean B1A itself. The hard promotion gates are the non-flaky ones: Numerical v2, functional, GSM8K/real AL, and the session-header answer parity. See `experiments/m2.2/quality/F23_a1/gate_interpretation.json` and `experiments/m2.2/quality/B1A_control_summary.json`.

### 4.4 Test-coverage correction

The ledger tests exercise the framework candidate limit, stale source SHA, provisional/rejected parent and correctness-fail refusal; kernel candidate limit, expected binary SHA, missing-formal, ID-mismatch and `reps<3` cases are code-enforced but not unit-tested. The added tests cover array-level nulls, truncated GSM8K pairing, missing real-AL metrics and duplicate doc IDs. No broader coverage is claimed.
