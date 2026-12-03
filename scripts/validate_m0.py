#!/usr/bin/env python3
"""M0 static validation for the RSI inference repository.

CPU-only, read-only checks. Never imports CUDA, never loads a model, never
starts a service. Intended to be run as:

    python3 -I scripts/validate_m0.py

Checks:
  1. YAML/JSON syntax for all tracked config files.
  2. Python and shell syntax.
  3. Local Markdown link targets exist.
  4. Sensitive-data scan (private IPs, hostnames, GPU UUIDs, real paths, tokens).
  5. Git large-file scan.
  6. Campaign budget policy unit tests.
  7. Skill manifest and compatibility-layer consistency.
  8. Required M0 deliverables exist.
  9. Gate matrix completeness (when the report exists).

Exit code 0 on success, 1 on any FAIL.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PASS: list[str] = []
FAIL: list[str] = []
WARN: list[str] = []
SKIP: list[str] = []


def ok(msg: str) -> None:
    PASS.append(msg)
    print(f"[PASS] {msg}")


def bad(msg: str) -> None:
    FAIL.append(msg)
    print(f"[FAIL] {msg}")


def warn(msg: str) -> None:
    WARN.append(msg)
    print(f"[WARN] {msg}")


def skip(msg: str) -> None:
    SKIP.append(msg)
    print(f"[SKIP] {msg}")


def section(title: str) -> None:
    print(f"\n== {title} ==")


def git_files() -> list[Path]:
    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    untracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
    ).stdout
    seen: dict[Path, None] = {}
    for p in (tracked + untracked).decode().split("\0"):
        if p:
            seen[ROOT / p] = None
    return list(seen)


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def check_yaml_json(files: list[Path]) -> None:
    section("YAML / JSON syntax")
    import yaml

    yaml_files = [p for p in files if p.suffix in {".yaml", ".yml"}]
    json_files = [p for p in files if p.suffix == ".json"]
    for p in yaml_files:
        try:
            with p.open("r", encoding="utf-8") as f:
                yaml.safe_load(f)
            ok(f"YAML parsed: {p.relative_to(ROOT)}")
        except Exception as e:  # noqa: BLE001
            bad(f"YAML invalid: {p.relative_to(ROOT)}: {e}")
    for p in json_files:
        try:
            with p.open("r", encoding="utf-8") as f:
                json.load(f)
            ok(f"JSON parsed: {p.relative_to(ROOT)}")
        except Exception as e:  # noqa: BLE001
            bad(f"JSON invalid: {p.relative_to(ROOT)}: {e}")
    if not yaml_files and not json_files:
        warn("no YAML/JSON files found")


def check_python_shell(files: list[Path]) -> None:
    section("Python / shell syntax")
    py_files = [p for p in files if p.suffix == ".py"]
    sh_files = [p for p in files if p.suffix == ".sh"]
    for p in py_files:
        r = run([sys.executable, "-I", "-m", "py_compile", str(p)])
        if r.returncode == 0:
            ok(f"Python compiles: {p.relative_to(ROOT)}")
        else:
            bad(f"Python syntax error: {p.relative_to(ROOT)}: {r.stderr.strip()[:300]}")
    for p in sh_files:
        r = run(["bash", "-n", str(p)])
        if r.returncode == 0:
            ok(f"Shell syntax OK: {p.relative_to(ROOT)}")
        else:
            bad(f"Shell syntax error: {p.relative_to(ROOT)}: {r.stderr.strip()[:300]}")


LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def in_vendored_skill(p: Path) -> bool:
    """True for files inside skills/<name>/ that ships upstream PROVENANCE.md."""
    try:
        rel = p.relative_to(ROOT)
    except ValueError:
        return False
    parts = rel.parts
    if len(parts) >= 3 and parts[0] == "skills":
        return (ROOT / "skills" / parts[1] / "PROVENANCE.md").exists()
    return False


def check_markdown_links(files: list[Path]) -> None:
    section("Markdown links")
    # Upstream-relative links inside vendored skills resolve only in the upstream
    # repository; they are excluded from local link checking by design.
    md_files = [p for p in files if p.suffix == ".md" and not in_vendored_skill(p)]
    failures = 0
    for p in md_files:
        text = p.read_text(encoding="utf-8", errors="replace")
        # ignore fenced code blocks
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for m in list(LINK_RE.finditer(text)) + list(IMG_RE.finditer(text)):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#", "<")):
                continue
            if any(ch in target for ch in "{}*"):
                continue
            target_path = target.split("#", 1)[0].strip()
            if not target_path:
                continue
            resolved = (p.parent / target_path).resolve()
            if resolved.exists():
                continue
            bad(f"broken link in {p.relative_to(ROOT)}: {target}")
            failures += 1
    if failures == 0:
        ok(f"markdown links resolve ({len(md_files)} files)")


# Public, generic detector patterns. Host/account/tenant-specific literals live in
# the gitignored configs/local/sensitive_patterns.local.yaml overlay so this file
# never commits the identifiers it is meant to find.
SENSITIVE_PATTERNS = [
    (re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"), "private IPv4"),
    (re.compile(r"\bGPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"), "GPU UUID"),
    (re.compile(r"/home/[a-z0-9_.-]+/"), "real local path"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b"), "GitHub token"),
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "API key"),
    (re.compile(r"BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY"), "private key"),
    (re.compile(r"(?i)\bpassword\s*[:=]\s*\S+"), "password literal"),
]
ALLOWED_SENSITIVE = {"127.0.0.1", "0.0.0.0", "255.255.255.255"}
LOCAL_SENSITIVE_FILE = ROOT / "configs" / "local" / "sensitive_patterns.local.yaml"


def load_local_sensitive_patterns() -> list[tuple[re.Pattern[str], str]]:
    """Load host/account-specific detector patterns from the gitignored overlay."""
    if not LOCAL_SENSITIVE_FILE.is_file():
        warn("local sensitive-pattern overlay absent; host/account-specific checks skipped")
        return []
    import yaml

    data = yaml.safe_load(LOCAL_SENSITIVE_FILE.read_text(encoding="utf-8")) or {}
    patterns: list[tuple[re.Pattern[str], str]] = []
    for item in data.get("patterns", []):
        patterns.append((re.compile(item["regex"]), item.get("label", "local identifier")))
    ok(f"loaded {len(patterns)} local sensitive-pattern overlay rule(s)")
    return patterns


def check_sensitive(files: list[Path]) -> None:
    section("Sensitive-data scan (tracked files)")
    hits = 0
    patterns = SENSITIVE_PATTERNS + load_local_sensitive_patterns()
    for p in files:
        if p.is_symlink() or not p.is_file():
            continue
        if not p.is_relative_to(ROOT):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat, label in patterns:
            for m in pat.finditer(text):
                value = m.group(0)
                if value in ALLOWED_SENSITIVE:
                    continue
                line = text.count("\n", 0, m.start()) + 1
                bad(f"sensitive {label} in {p.relative_to(ROOT)}:{line}")
                hits += 1
    if hits == 0:
        ok("no sensitive identifiers in tracked files")


def check_large_files(files: list[Path]) -> None:
    section("Large-file scan")
    largest = 0
    for p in files:
        if p.is_symlink() or not p.is_file():
            continue
        size = p.stat().st_size
        largest = max(largest, size)
        if size > 10 * 1024 * 1024:
            bad(f"tracked file >10 MiB: {p.relative_to(ROOT)} ({size / 1048576:.1f} MiB)")
        elif size > 2 * 1024 * 1024:
            warn(f"tracked file >2 MiB: {p.relative_to(ROOT)} ({size / 1048576:.1f} MiB)")
    ok(f"largest tracked file is {largest / 1024:.1f} KiB")


def check_campaign_budget() -> None:
    section("Campaign budget logic unit tests")
    import yaml

    path = ROOT / "configs/campaigns/RSI-001.yaml"
    if not path.is_file():
        bad("configs/campaigns/RSI-001.yaml missing")
        return
    try:
        c = yaml.safe_load(path.read_text())
    except Exception as e:  # noqa: BLE001
        bad(f"campaign YAML unreadable: {e}")
        return

    tests = []

    def t(name: str, cond: bool, detail: str = "") -> None:
        tests.append((name, bool(cond), detail))

    cand = c.get("candidates", {})
    t("framework candidates <= 4", cand.get("framework", {}).get("max_candidates", 99) <= 4)
    t("kernel candidates <= 4", cand.get("kernel", {}).get("max_candidates", 99) <= 4)
    t("total candidates <= 8", cand.get("total_max", 99) <= 8)
    t("framework+kernel equals total max",
      cand.get("framework", {}).get("max_candidates", 0) + cand.get("kernel", {}).get("max_candidates", 0)
      == cand.get("total_max", -1))
    ap = c.get("attempt_policy", {})
    t("attempts per candidate <= 3", ap.get("max_attempts_per_candidate", 99) <= 3)
    t("total attempts == per-candidate x candidates",
      ap.get("max_total_attempts") == ap.get("max_attempts_per_candidate", 0) * cand.get("total_max", 0))
    b = c.get("budgets", {})
    t("M0 GPU-hours == 0", b.get("m0_gpu_hours") == 0)
    t("budget approval status is NOT_APPROVED", b.get("approval_status") == "NOT_APPROVED")
    alloc = b.get("gpu_hours", {})
    t("GPU-hour allocations sum <= total",
      sum(v for v in alloc.values() if isinstance(v, (int, float))) <= b.get("gpu_hours_total", -1))
    t("final-validation reserve exists", alloc.get("final_validation_reserved", 0) > 0)
    t("model download forbidden", b.get("model_download_allowed") is False)
    corr = c.get("correctness", {})
    t("correctness mandatory", corr.get("mandatory") is True)
    t("isolation mandatory", c.get("isolation", {}).get("mandatory") is True)
    t("performance target not mandatory", c.get("objective", {}).get("target_mandatory") is False)
    t("baseline not falsely frozen", c.get("baseline", {}).get("frozen") is False)
    t("campaign not started", c.get("campaign", {}).get("status") == "NOT_STARTED")
    t("target status NOT_EVALUATED", c.get("result", {}).get("target_status") == "NOT_EVALUATED")
    t("redownload forbidden", c.get("model", {}).get("redownload_forbidden") is True)
    t("attempt policy is PROPOSED", ap.get("status") == "PROPOSED")

    for name, passed, detail in tests:
        if passed:
            ok(f"budget test: {name}")
        else:
            bad(f"budget test failed: {name} {detail}")


ALLOWED_SKILL_STATUS = {"INSTALLED", "STATIC_VALIDATED", "RUNTIME_UNVERIFIED", "DEFERRED", "BLOCKED"}


def check_skills() -> None:
    section("Skill manifest / compatibility layers")
    import yaml

    sources = ROOT / "skills/SOURCES.yaml"
    if not sources.is_file():
        bad("skills/SOURCES.yaml missing")
        return
    try:
        doc = yaml.safe_load(sources.read_text()) or {}
    except Exception as e:  # noqa: BLE001
        bad(f"skills/SOURCES.yaml invalid: {e}")
        return
    entries = doc.get("sources", [])
    if not entries:
        bad("skills/SOURCES.yaml has no sources")
        return
    required = {"id", "upstream", "commit", "license", "local_path", "install_status",
                "claude_code", "antigravity"}
    canonical_dirs = set()
    for i, e in enumerate(entries):
        missing = required - set(e)
        if missing:
            bad(f"skill source #{i} missing fields: {sorted(missing)}")
            continue
        if e["install_status"] not in ALLOWED_SKILL_STATUS:
            bad(f"skill {e['id']}: invalid install_status {e['install_status']}")
        lp = ROOT / e["local_path"]
        if lp.exists():
            canonical_dirs.add(lp.name)
            skill_md = lp / "SKILL.md" if lp.is_dir() else lp
            if lp.is_dir() and not skill_md.exists():
                warn(f"skill {e['id']}: no SKILL.md at {e['local_path']}")
            if skill_md.is_file():
                head = skill_md.read_text(encoding="utf-8", errors="replace")[:2000]
                if not head.startswith("---") or "name:" not in head or "description:" not in head:
                    bad(f"skill {e['id']}: SKILL.md frontmatter missing name/description")
                else:
                    ok(f"skill {e['id']}: SKILL.md frontmatter present")
        else:
            if e["install_status"] in {"INSTALLED", "STATIC_VALIDATED"}:
                bad(f"skill {e['id']}: declared {e['install_status']} but {e['local_path']} missing")
            else:
                skip(f"skill {e['id']}: local path absent (status={e['install_status']})")
    # Compatibility layers must resolve to the canonical source when present.
    for layer in (ROOT / ".claude/skills", ROOT / ".agents/skills"):
        if not layer.is_dir():
            bad(f"missing compatibility layer: {layer.relative_to(ROOT)}")
            continue
        for name in canonical_dirs:
            link = layer / name
            if not link.exists():
                bad(f"{layer.relative_to(ROOT)}: missing entry for canonical skill {name}")
                continue
            target = link.resolve()
            expected = (ROOT / "skills" / name).resolve()
            if target == expected:
                ok(f"{layer.relative_to(ROOT)}/{name} -> canonical")
            else:
                bad(f"{layer.relative_to(ROOT)}/{name} resolves to {target}, expected {expected}")


REQUIRED_FILES = [
    "README.md", "AGENTS.md", "CLAUDE.md", "THIRD_PARTY_NOTICES.md", ".gitignore",
    "docs/RSI_PROTOCOL.md", "docs/OPTIMIZATION_BUDGET_POLICY.md",
    "docs/m0/ENVIRONMENT_INVENTORY.md", "docs/m0/MODEL_INVENTORY.md",
    "docs/m0/INFERENCEX_BASELINE_AUDIT.md", "docs/m0/SKILL_AUDIT.md",
    "docs/m0/RESOURCE_ISOLATION_PLAN.md", "docs/m0/HANDOFF_M1.md",
    "configs/campaigns/RSI-001.yaml", "configs/resources.example.yaml",
    "configs/local/models.example.yaml", "configs/local/resources.example.yaml",
    "baselines/inferencex/README.md", "baselines/inferencex/manifest.yaml",
    "baselines/inferencex/launch-reference.sh", "baselines/inferencex/benchmark-reference.sh",
    "knowledge/README.md", "knowledge/blackwell.md", "knowledge/deepseek-v41-flash.md",
    "knowledge/framework-optimization.md", "knowledge/kernel-optimization.md",
    "knowledge/upstream-optimization-index.yaml",
    "skills/SOURCES.yaml", "scripts/preflight-readonly.sh",
    "reports/M0_PREPARATION_REPORT.md",
]


def check_required() -> None:
    section("Required deliverables")
    for rel in REQUIRED_FILES:
        p = ROOT / rel
        if p.exists():
            ok(f"present: {rel}")
        else:
            bad(f"missing: {rel}")


def check_reference_guards() -> None:
    section("Reference-script guards")
    for rel in ("baselines/inferencex/launch-reference.sh", "baselines/inferencex/benchmark-reference.sh"):
        p = ROOT / rel
        if not p.is_file():
            bad(f"missing reference script: {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if "M0_GUARD" in text and "RSI_M1_APPROVED" in text:
            ok(f"guard present: {rel}")
        else:
            bad(f"reference script lacks M0 guard: {rel}")


GATE_STATUSES = {"PASS", "FAIL", "BLOCKED", "PARTIAL", "NOT_TESTED", "NOT_APPLICABLE"}


def check_gate_matrix() -> None:
    section("Gate matrix")
    report = ROOT / "reports/M0_PREPARATION_REPORT.md"
    if not report.is_file():
        bad("gate matrix report missing")
        return
    text = report.read_text(encoding="utf-8", errors="replace")
    missing = [f"M0-G{i:02d}" for i in range(1, 21) if f"M0-G{i:02d}" not in text]
    if missing:
        bad(f"gate matrix missing entries: {missing}")
    else:
        ok("all 20 gate IDs present")
    for gate in re.findall(r"M0-G\d{2}[^\n]*", text):
        tokens = set(re.findall(r"\b(?:PASS|FAIL|BLOCKED|PARTIAL|NOT_TESTED|NOT_APPLICABLE)\b", gate))
        if not tokens & GATE_STATUSES:
            warn(f"gate row lacks a status token: {gate[:80]}")


def main() -> int:
    print(f"repository: {ROOT}")
    files = git_files()
    print(f"tracked files: {len(files)}")
    check_yaml_json(files)
    check_python_shell(files)
    check_markdown_links(files)
    check_sensitive(files)
    check_large_files(files)
    check_campaign_budget()
    check_skills()
    check_required()
    check_reference_guards()
    check_gate_matrix()

    section("Summary")
    print(f"PASS={len(PASS)} WARN={len(WARN)} FAIL={len(FAIL)} SKIP={len(SKIP)}")
    if FAIL:
        print("\nFailures:")
        for f in FAIL:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
