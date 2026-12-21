"""Generate publication-quality RSI figures (PNG via matplotlib, with clean SVG fallback)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_svg_curve(out_path: Path, title: str, xs: List[int], ys: List[float], y_label: str) -> None:
    """Zero-dependency SVG line plot fallback when matplotlib is unavailable."""
    w, h, pad = 720, 380, 65
    y_min = min(min(ys), 0.0) - 0.002
    y_max = max(max(ys), 0.005) + 0.002
    x_min, x_max = min(xs), max(max(xs), min(xs) + 1)

    def sx(x: float) -> float:
        return pad + (x - x_min) / (x_max - x_min) * (w - 2 * pad)

    def sy(y: float) -> float:
        return h - pad - (y - y_min) / (y_max - y_min) * (h - 2 * pad)

    pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
    y0 = sy(0.0)
    circles = "\n".join(
        f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4.5" fill="#1d4ed8"/>'
        for x, y in zip(xs, ys)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{w/2}" y="30" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#0f172a">{title}</text>
  <line x1="{pad}" y1="{y0:.1f}" x2="{w-pad}" y2="{y0:.1f}" stroke="#94a3b8" stroke-dasharray="4,4"/>
  <rect x="{pad}" y="{pad}" width="{w-2*pad}" height="{h-2*pad}" fill="none" stroke="#cbd5e1"/>
  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{pts}"/>
  {circles}
  <text x="{w/2}" y="{h-18}" text-anchor="middle" font-family="sans-serif" font-size="13" fill="#334155">RSI Generation</text>
  <text x="20" y="{h/2}" text-anchor="middle" transform="rotate(-90 20 {h/2})" font-family="sans-serif" font-size="13" fill="#334155">{y_label}</text>
</svg>
"""
    out_path.write_text(svg, encoding="utf-8")


def plot_run_evolution(run_dir: Path, out_dir: Path) -> None:
    records = load_jsonl(run_dir / "rsi_decisions.jsonl")
    if not records:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    gens = [r["generation"] for r in records]
    best_cand_gains = [
        max((b.get("decision", {}).get("composite_gain", -1.0) for b in r["branches"][1:]), default=0.0)
        for r in records
    ]
    selected_gains = [r["selected_composite_gain"] for r in records]
    step_cs = [r["step_multiplier_after"] for r in records]
    rule_gens = [r["generation"] for r in records if r.get("newly_synthesized_verifier_rules")]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
        ax1.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0)
        ax1.plot(gens, [g * 100 for g in best_cand_gains], "o--", color="#93c5fd", label="Best Candidate Gain (%)")
        ax1.plot(gens, [g * 100 for g in selected_gains], "s-", color="#1d4ed8", linewidth=2.0, label="Adopted Gain vs Keep-Control (%)")
        for rg in rule_gens:
            ax1.axvline(rg, color="#dc2626", linestyle=":", alpha=0.75, label="Self-Verifier Patch" if rg == rule_gens[0] else None)
        ax1.set_ylabel("Counterfactual Gain (%)")
        ax1.set_title("Three-Layer Pure RSI: Counterfactual Gain & Self-Verifier Synthesis")
        ax1.legend(loc="best", frameon=True)
        ax1.grid(True, alpha=0.25)

        ax2.plot(gens, step_cs, "d-", color="#0f766e", linewidth=2.0, label="Meta-Strategy Search Scale c")
        ax2.set_xlabel("RSI Generation")
        ax2.set_ylabel("Search Multiplier c")
        ax2.legend(loc="best", frameon=True)
        ax2.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "fig1_rsi_evolution.png", dpi=220)
        plt.close(fig)
    except Exception:
        write_svg_curve(
            out_dir / "fig1_rsi_evolution.svg",
            "Three-Layer Pure RSI: Adopted Counterfactual Gain vs Control",
            gens,
            selected_gains,
            "Relative Gain",
        )


def plot_comparison(comparison_json: Path, out_dir: Path) -> None:
    if not comparison_json.is_file():
        return
    data = json.loads(comparison_json.read_text(encoding="utf-8"))
    runs = data.get("runs", {})
    if not runs:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(runs.keys())
    ext_rmse = [runs[n]["validation"]["spatial"]["wind"]["extreme_vector_rmse_m_s"] or 0.0 for n in names]
    mean_mse = [runs[n]["three_mode_mean_mse"] * 1000.0 for n in names]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
        ax1.bar(names, ext_rmse, color="#2563eb", alpha=0.85)
        ax1.set_ylabel("Spatial Extreme Wind Vector RMSE (m/s)")
        ax1.set_title("Extreme Wind Reconstruction Error (Lower is Better)")
        ax1.tick_params(axis="x", rotation=20)
        ax1.grid(axis="y", alpha=0.25)

        ax2.bar(names, mean_mse, color="#0f766e", alpha=0.85)
        ax2.set_ylabel("3-Mode Mean Masked MSE (x1e-3)")
        ax2.set_title("Global Reconstruction Fidelity Guardrail")
        ax2.tick_params(axis="x", rotation=20)
        ax2.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(out_dir / "fig2_ablation_comparison.png", dpi=220)
        plt.close(fig)
    except Exception:
        pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--comparison-json", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    plot_run_evolution(args.run_dir, args.output_dir)
    if args.comparison_json:
        plot_comparison(args.comparison_json, args.output_dir)
    print(f"Saved RSI visualization figures to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
