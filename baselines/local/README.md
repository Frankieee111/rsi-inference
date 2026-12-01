# Local Baseline (B1) — DeepSeek V4.1 Flash 1017 on 4× B200

This directory contains the frozen M1 local baseline (`B1`) recipe, distinct from the read-only InferenceX reference files in `baselines/inferencex/`.

## Files

- `manifest.yaml` — frozen B1 specification (model revision, container digest, isolation, parallelism, serving args, benchmark & accuracy protocol).
- `launch.sh` — production launcher enforcing UUID device allowlist, non-root execution, capability drops, read-only model mount, offline HF mode, and deadline/disk checks.
- `benchmark.sh` — AgentX/AIPerf C=66 3600s runner (`semianalysis_cc_traces_weka_062126`).
- `environment-manifest.yaml` — verified container & client package versions.
- `tokenizer_manifest.yaml` & `tokenizer_tests/` — frozen prompt-encoding alignment tests.
- `quality/` — functional, numerical, GSM8K (`n_eff=1319`), and local multi-domain correctness suite.
- `results/` & `summary.json` — formal benchmark summaries and B0/B1 comparison.
- `BASELINE_FREEZE.json` — cryptographic integrity record of small baseline configs, scripts, quality manifest, and benchmark summaries.
