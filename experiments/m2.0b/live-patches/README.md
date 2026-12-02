# M2.0B live-patch experiments — none applied

No live patch was staged, committed, or rolled back. Every DP4 transaction was
refused in phase 1 with `participant_missing` for `dp1, dp2, dp3` before any
state mutation. The only control-plane artifacts are the probe replies in
`runs/m2.0b/b1p_synthetic/launch3/control_probe.json` (gitignored).

Evidence:
- `reports/m2.0b/LIVE_PATCH_QUALIFICATION.md`
- `reports/m2.0b/DP4_PARTICIPANT_MANIFEST.json`
- `reports/m2.0b/STATE_PRESERVATION_EVIDENCE.md`

Do not create L1/L2/L3/L4 directories: those experiment classes were not reached.
