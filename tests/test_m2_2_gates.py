#!/usr/bin/env python3
"""Controlled negative & positive unit tests for M2.2 Evaluator v2, Sandbox, GSM8K Gate & Lineage Ledger."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import m2_2_numerical_gate as num_gate
import m2_2_local_suite as local_suite
import m2_2_gsm8k_gate as gsm8k_gate
import m2_2_ledger as ledger


REF_NUM_PATH = Path("baselines/aligned/quality/numerical_reference.json")
REF_GSM_RESULTS = Path("runs/m1.1/gsm8k_raw/results_2026-12-02T02-18-14.497131.json")
REF_GSM_SAMPLES = Path("runs/m1.1/gsm8k_raw/samples_gsm8k_2026-12-02T02-18-14.497131.jsonl")
M21_GSM_RESULTS = Path("runs/m2.1/final_val/b1a_correctness/gsm8k_raw/results_2026-12-02T21-56-02.396089.json")
M21_GSM_SAMPLES = Path("runs/m2.1/final_val/b1a_correctness/gsm8k_raw/samples_gsm8k_2026-12-02T21-56-02.396089.jsonl")
K01_NUM_PATH = Path("runs/m2.1/final_val/k01_correctness/numerical_results.json")


def make_clean_cur_from_ref(ref: dict) -> dict:
    cur = copy.deepcopy(ref)
    for rec in cur["records"]:
        rec["run2"] = copy.deepcopy(rec["run1"])
    return cur


class TestNumericalGateV2(unittest.TestCase):
    def setUp(self) -> None:
        self.ref = json.loads(REF_NUM_PATH.read_text(encoding="utf-8"))

    def test_clean_reference_passes(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["repeatability_gate"]["text_matches"], 8)
        self.assertEqual(v["reference_parity_gate"]["text_matches"], 8)

    def test_missing_case_id_fails(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"] = cur["records"][:-1]
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")
        self.assertTrue(any("missing expected" in e for e in v["schema_errors"]))

    def test_duplicate_case_id_fails(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][1] = copy.deepcopy(cur["records"][0])
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")
        self.assertTrue(any("duplicate" in e for e in v["schema_errors"]))

    def test_shortened_token_and_logprob_array_fails(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][0]["run1"]["tokens"] = cur["records"][0]["run1"]["tokens"][:-2]
        cur["records"][0]["run1"]["token_logprobs"] = cur["records"][0]["run1"]["token_logprobs"][:-2]
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")
        self.assertTrue(any("token count" in e for e in v["reference_parity_gate"]["errors"]))

    def test_empty_arrays_fail_not_zero_diff(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][0]["run1"]["tokens"] = []
        cur["records"][0]["run1"]["token_logprobs"] = []
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")
        self.assertIsNone(v["reference_parity_gate"]["max_logprob_abs_diff"])

    def test_unexpected_null_logprob_fails(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][0]["run1"]["token_logprobs"][0] = None
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")
        self.assertTrue(any("null" in e for e in v["schema_errors"]))

    def test_nan_in_run2_fails(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][2]["run2"]["token_logprobs"][0] = float("nan")
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")
        self.assertTrue(any("non-finite" in e for e in v["schema_errors"]))

    def test_inf_in_run1_fails(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][2]["run1"]["token_logprobs"][0] = float("inf")
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")

    def test_repeatable_but_wrong_vs_ref_fails(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][3]["run1"]["text"] += " WRONG"
        cur["records"][3]["run2"]["text"] += " WRONG"
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")
        self.assertEqual(v["repeatability_gate"]["status"], "PASS")
        self.assertEqual(v["reference_parity_gate"]["status"], "FAIL")

    def test_above_tolerance_diff_fails_and_unapproved_tolerance_fails(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][1]["run1"]["token_logprobs"][0] += 0.05
        cur["records"][1]["run2"]["token_logprobs"][0] += 0.05
        # Default strict fails
        v1 = num_gate.validate_numerical_gate(cur, self.ref, tolerance=0.0)
        self.assertEqual(v1["status"], "FAIL")
        # Relaxing without owner approval fails
        v2 = num_gate.validate_numerical_gate(cur, self.ref, tolerance=0.1, owner_approved_tolerance=False)
        self.assertEqual(v2["status"], "FAIL")
        # Exceeding approved tolerance fails
        v3 = num_gate.validate_numerical_gate(cur, self.ref, tolerance=0.01, owner_approved_tolerance=True)
        self.assertEqual(v3["status"], "FAIL")

    def test_historical_k01_a1_fails_strict_gate(self) -> None:
        if K01_NUM_PATH.is_file():
            k01 = json.loads(K01_NUM_PATH.read_text(encoding="utf-8"))
            # Even ignoring missing run2 in legacy schema, reference parity fails 5/8
            v = num_gate.validate_numerical_gate(k01, self.ref)
            self.assertEqual(v["status"], "FAIL")
            self.assertEqual(v["reference_parity_gate"]["status"], "FAIL")

    def test_array_level_null_token_logprobs_fails_closed(self) -> None:
        cur = make_clean_cur_from_ref(self.ref)
        cur["records"][0]["run1"]["token_logprobs"] = None
        v = num_gate.validate_numerical_gate(cur, self.ref)
        self.assertEqual(v["status"], "FAIL")
        self.assertTrue(
            any("token_logprobs" in e for e in v["schema_errors"]),
            v["schema_errors"],
        )


class TestLocalSuiteSandbox(unittest.TestCase):
    def test_valid_code_passes_sandbox(self) -> None:
        ok, detail = local_suite.run_python_test_sandboxed(
            "def add(a, b):\n    return a + b\n",
            "assert add(2, 3) == 5",
        )
        self.assertTrue(ok, detail)

    def test_network_blocked_in_sandbox(self) -> None:
        ok, detail = local_suite.run_python_test_sandboxed(
            "import socket\ns = socket.socket()\ns.connect(('1.1.1.1', 80))\n",
            "pass",
        )
        self.assertFalse(ok)

    def test_host_or_fs_write_blocked_in_sandbox(self) -> None:
        ok, detail = local_suite.run_python_test_sandboxed(
            "open('/tmp/evil.txt', 'w').write('x')\n",
            "pass",
        )
        self.assertFalse(ok)

    def test_infinite_loop_cpu_limit_blocked_in_sandbox(self) -> None:
        ok, detail = local_suite.run_python_test_sandboxed(
            "while True:\n    pass\n",
            "pass",
            timeout_s=4,
        )
        self.assertFalse(ok)


class TestGSM8KGate(unittest.TestCase):
    def test_m21_b1a_gsm8k_passes_against_m11(self) -> None:
        if M21_GSM_RESULTS.is_file() and REF_GSM_SAMPLES.is_file():
            v = gsm8k_gate.evaluate_gsm8k_gate(M21_GSM_RESULTS, M21_GSM_SAMPLES, REF_GSM_SAMPLES)
            self.assertEqual(v["status"], "PASS", v)
            self.assertEqual(v["paired_matrix"]["correct_to_incorrect_count"], 6)
            self.assertEqual(v["paired_matrix"]["incorrect_to_correct_count"], 6)

    def test_low_strict_or_wrong_neff_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "res.json"
            raw = json.loads(REF_GSM_RESULTS.read_text(encoding="utf-8"))
            raw["results"]["gsm8k"]["exact_match,strict-match"] = 0.9500
            raw["n-samples"]["gsm8k"]["effective"] = 1000
            p.write_text(json.dumps(raw), encoding="utf-8")
            v = gsm8k_gate.evaluate_gsm8k_gate(p, REF_GSM_SAMPLES, REF_GSM_SAMPLES)
            self.assertEqual(v["status"], "FAIL")
            self.assertTrue(any("0.95" in e for e in v["errors"]))
            self.assertTrue(any("n_eff=1000" in e for e in v["errors"]))

    def test_truncated_paired_intersection_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "samples_gsm8k_trunc.jsonl"
            rows = []
            for line in REF_GSM_SAMPLES.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("filter") == "strict-match" and int(r["doc_id"]) == 0:
                    r["doc_id"] = "9999"  # still 1319 unique IDs, but one is absent from the reference
                rows.append(json.dumps(r))
            p.write_text("\n".join(rows) + "\n", encoding="utf-8")
            v = gsm8k_gate.evaluate_gsm8k_gate(REF_GSM_RESULTS, p, REF_GSM_SAMPLES)
            self.assertEqual(v["status"], "FAIL")
            self.assertTrue(any("paired doc intersection" in e for e in v["errors"]), v["errors"])

    def test_missing_real_al_metrics_fails_closed_when_required(self) -> None:
        v = gsm8k_gate.evaluate_gsm8k_gate(
            REF_GSM_RESULTS,
            REF_GSM_SAMPLES,
            REF_GSM_SAMPLES,
            pre_metrics_path=Path("does/not/exist_pre.txt"),
            post_metrics_path=Path("does/not/exist_post.txt"),
            require_real_al=True,
        )
        self.assertEqual(v["status"], "FAIL")
        self.assertTrue(
            any("real DSpark acceptance cannot be verified" in e for e in v["errors"]),
            v["errors"],
        )

    def test_duplicate_doc_id_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "samples_gsm8k_dup.jsonl"
            lines = [
                line for line in REF_GSM_SAMPLES.read_text(encoding="utf-8").split("\n")
                if line.strip()
            ]
            p.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                gsm8k_gate.evaluate_gsm8k_gate(REF_GSM_RESULTS, p, REF_GSM_SAMPLES)


class TestLineageAndBudgetLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.base = Path(self.td.name) / "exp"
        self.wt1 = Path(self.td.name) / "vllm"
        self.wt2 = Path(self.td.name) / "fi"
        self.wt1.mkdir(parents=True)
        self.wt2.mkdir(parents=True)
        (self.wt1 / "a.py").write_text("x = 1\n", encoding="utf-8")
        (self.wt2 / "b.py").write_text("y = 2\n", encoding="utf-8")
        ledger.init_ledgers(self.base, Path("configs/local/m2_2_resources.local.yaml"), self.wt1, self.wt2)

    def tearDown(self) -> None:
        self.td.cleanup()

    def test_provisional_and_failed_parent_refused(self) -> None:
        prov = ledger.compute_combined_provenance(self.wt1, self.wt2)
        ledger.promote_candidate(
            self.base, "K_PROV", "k_prov", 3450.0, 3440.0, ["p.patch"],
            prov["source_tree_sha256"], prov["binary_provenance_sha256"], provisional=True
        )
        with self.assertRaisesRegex(ValueError, "REFUSED_PARENT_PROVISIONAL"):
            ledger.register_candidate(self.base, {
                "candidate_id": "F21", "category": "framework", "parent_id": "K_PROV",
                "title": "t", "target_files": ["a.py"], "falsifiable_mechanism": "m",
                "supporting_evidence": ["e"], "expected_critical_path_impact": "1%",
            })
        with self.assertRaisesRegex(ValueError, "REFUSED_PARENT_UNQUALIFIED"):
            ledger.register_candidate(self.base, {
                "candidate_id": "F21", "category": "framework", "parent_id": "REJECTED_X",
                "title": "t", "target_files": ["a.py"], "falsifiable_mechanism": "m",
                "supporting_evidence": ["e"], "expected_critical_path_impact": "1%",
            })

    def test_stale_binary_or_source_parent_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "REFUSED_STALE_SOURCE"):
            ledger.register_candidate(self.base, {
                "candidate_id": "F21", "category": "framework", "parent_id": "B1A",
                "title": "t", "target_files": ["a.py"], "falsifiable_mechanism": "m",
                "supporting_evidence": ["e"], "expected_critical_path_impact": "1%",
            }, expected_parent_source_sha="deadbeef")

    def test_incomplete_promotion_refused(self) -> None:
        corr_p = Path(self.td.name) / "corr.json"
        corr_p.write_text(json.dumps({"overall_status": "FAIL"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "REFUSED_PROMOTION_CORRECTNESS"):
            ledger.promote_candidate(
                self.base, "F21", "f21", 3500.0, 3490.0, ["f21.patch"],
                "abc", "def", provisional=False, correctness_report_path=corr_p, dispatch_proven=True
            )

    def test_attempt_category_and_reserve_limits_enforced(self) -> None:
        # 5th framework candidate refused
        for i in range(4):
            ledger.register_candidate(self.base, {
                "candidate_id": f"F2{i+1}", "category": "framework", "parent_id": "B1A",
                "title": "t", "target_files": ["a.py"], "falsifiable_mechanism": "m",
                "supporting_evidence": ["e"], "expected_critical_path_impact": "1%",
            })
        with self.assertRaisesRegex(ValueError, "REFUSED_FRAMEWORK_LIMIT"):
            ledger.register_candidate(self.base, {
                "candidate_id": "F25", "category": "framework", "parent_id": "B1A",
                "title": "t", "target_files": ["a.py"], "falsifiable_mechanism": "m",
                "supporting_evidence": ["e"], "expected_critical_path_impact": "1%",
            })
        # 4th attempt on F21 refused
        for _ in range(3):
            ledger.record_attempt(
                self.base, "F21", "framework", "B1A", "f21_ax", "p.patch", True, "NOT_TESTED", True, "REJECTED_NO_GAIN"
            )
        with self.assertRaisesRegex(ValueError, "REFUSED_CANDIDATE_ATTEMPTS"):
            ledger.record_attempt(
                self.base, "F21", "framework", "B1A", "f21_a4", "p.patch", True, "NOT_TESTED", True, "REJECTED_NO_GAIN"
            )
        # Reserve protection: if 130 GPUh used (30 remaining <= 32 reserve), candidate session refused
        b_path = ledger.ledger_paths(self.base)["budget"]
        b = json.loads(b_path.read_text())
        b["usage"]["gpu_hours_used"] = 130.0
        b_path.write_text(json.dumps(b))
        with self.assertRaisesRegex(ValueError, "REFUSED_RESERVE_PROTECTED"):
            ledger.start_session(self.base, "phase7_9_candidates", "test", "F22", "c", 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
