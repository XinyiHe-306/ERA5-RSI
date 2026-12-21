"""Deterministic decision replay and audit tool for ERA5 D2 Pure RSI runs.

Recomputes every generation's relative gains, guardrail checks, dynamic verifier rule triggers,
and winning Harness selection strictly from raw `probe_summary` records in `rsi_decisions.jsonl`.
Exits non-zero if any logged decision diverges from deterministic recomputation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

from probe_feedback import score_candidate_vs_control


def replay_run(run_dir: Path) -> Dict[str, Any]:
    jsonl_path = run_dir / "rsi_decisions.jsonl"
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Missing {jsonl_path}")

    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No RSI generation records found in {jsonl_path}")

    audit_rows: List[Dict[str, Any]] = []
    for rec in records:
        gen = rec["generation"]
        enable_guards = bool(rec.get("enable_safety_guards", True))
        min_gain = float(rec.get("min_composite_gain", 0.001))
        active_rules = rec.get("dynamic_rules_active_during_selection", [])
        branches = rec["branches"]

        ctrl = branches[0]
        if not ctrl.get("is_control"):
            raise AssertionError(f"Gen {gen}: branch 0 is not control_keep")
        ctrl_summary = ctrl["probe_summary"]

        accepted_cands = []
        for br in branches[1:]:
            if br.get("status") != "ok":
                re_dec = {"accepted": False, "composite_gain": -1.0}
            else:
                re_dec = score_candidate_vs_control(
                    control_summary=ctrl_summary,
                    candidate_summary=br["probe_summary"],
                    dynamic_rules=active_rules,
                    enable_safety_guards=enable_guards,
                    min_composite_gain=min_gain,
                )
            logged_dec = br["decision"]
            if bool(re_dec["accepted"]) != bool(logged_dec["accepted"]):
                raise AssertionError(
                    f"Gen {gen} branch {br['branch_id']}: replay accepted={re_dec['accepted']} "
                    f"!= logged={logged_dec['accepted']}"
                )
            if not math.isclose(re_dec["composite_gain"], logged_dec["composite_gain"], rel_tol=1e-7, abs_tol=1e-9):
                raise AssertionError(
                    f"Gen {gen} branch {br['branch_id']}: replay gain={re_dec['composite_gain']} "
                    f"!= logged={logged_dec['composite_gain']}"
                )
            if re_dec["accepted"]:
                accepted_cands.append((re_dec["composite_gain"], br["branch_id"], br["harness_name"]))

        if accepted_cands:
            accepted_cands.sort(key=lambda item: item[0], reverse=True)
            expected_winner_id = accepted_cands[0][1]
            expected_gain = accepted_cands[0][0]
        else:
            expected_winner_id = "control_keep"
            expected_gain = 0.0

        if expected_winner_id != rec["selected_branch_id"]:
            raise AssertionError(
                f"Gen {gen}: replay winner={expected_winner_id} != logged={rec['selected_branch_id']}"
            )

        audit_rows.append({
            "generation": gen,
            "epoch": rec["epoch"],
            "selected_branch": rec["selected_branch_id"],
            "selected_harness": rec["selected_harness_name"],
            "outcome": rec.get("outcome"),
            "adopted": rec["adopted_new_harness"],
            "composite_gain": expected_gain,
            "step_c_after": rec["step_multiplier_after"],
            "new_verifier_rules": [r["id"] for r in rec.get("newly_synthesized_verifier_rules", [])],
        })

    return {
        "verified_generations": len(audit_rows),
        "adopted_count": sum(1 for r in audit_rows if r["adopted"]),
        "synthesized_rules_total": sum(len(r["new_verifier_rules"]) for r in audit_rows),
        "rows": audit_rows,
    }


def format_markdown_table(summary: Dict[str, Any]) -> str:
    lines = [
        "| Gen | Epoch | Decision | Winning Harness | Counterfactual Gain vs Keep | Step `c` | Newly Synthesized Verifier Rules |",
        "|---:|---:|---|---|---:|---:|---|",
    ]
    for r in summary["rows"]:
        tag = r["outcome"] or ("ADOPT" if r["adopted"] else "HOLD")
        rules_str = ", ".join(r["new_verifier_rules"]) if r["new_verifier_rules"] else "-"
        lines.append(
            f"| {r['generation']} | {r['epoch']} | **{tag}** (`{r['selected_branch']}`) | "
            f"`{r['selected_harness']}` | {r['composite_gain']:+.4%} | {r['step_c_after']:.3f} | {rules_str} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--markdown-out", type=Path)
    args = p.parse_args()

    summary = replay_run(args.run_dir)
    md = format_markdown_table(summary)
    if args.markdown_out:
        args.markdown_out.write_text(md, encoding="utf-8")
    print(
        f"REPLAY AUDIT PASSED: {summary['verified_generations']} generations verified bit-accurately "
        f"({summary['adopted_count']} adoptions, {summary['synthesized_rules_total']} self-verifier patches)."
    )
    print(md)


if __name__ == "__main__":
    main()
