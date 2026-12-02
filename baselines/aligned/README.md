# B1A — InferenceX-Aligned Local Baseline (DeepSeek V4.1 Flash-1017 on 4× B200)

This directory contains the **B1A** aligned local baseline configuration, launch scripts, correctness requalification results, and formal benchmark summaries produced during **M1.1**.

Frozen M1 baseline **B1** in [`baselines/local/`](../local/README.md) is preserved unmodified for controlled comparison.

## Key Difference Between B1 and B1A

- **B1 (`baselines/local/`):** AgentX sent requests directly to vLLM's internal Rust DP4 frontend (`127.0.0.1:30001`), dispersing multi-turn sessions across DP ranks `0..3` (`76.259%` prefix cache hit rate, `2,322.70` tok/s mean).
- **B1A (`baselines/aligned/`):** Deploys `vllm-router==0.1.14` (`--policy consistent_hash --intra-node-data-parallel-size 4 --disable-retries`) on `127.0.0.1:30000` in front of the identical vLLM DP4/EP4 container on `127.0.0.1:30001`, matching SemiAnalysis InferenceX Run [`41894132869`](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/41894132869).

## Contents

- [`manifest.yaml`](manifest.yaml) — Frozen B1A deployment, router, hardware isolation, benchmark, and accuracy specification.
- [`launch.sh`](launch.sh) — Non-root, UUID-allowlisted, capability-dropped vLLM worker launcher (`127.0.0.1:30001`).
- [`install-router.sh`](install-router.sh) / [`launch-router.sh`](launch-router.sh) — Isolated `.venv/vllm-router` (`vllm-router==0.1.14`) setup and sidecar launcher (`127.0.0.1:30000`).
- [`benchmark.sh`](benchmark.sh) — AgentX (`C=66`, `3,600 s`) runner targeting `:30000` and scraping worker Prometheus metrics at `:30001/metrics`.
- [`BASELINE_FREEZE.json`](BASELINE_FREEZE.json) & [`summary.json`](summary.json) — Frozen aligned baseline record and 3-run formal statistics (populated after Phase 5 & Phase 9).
