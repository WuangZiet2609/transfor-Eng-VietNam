"""Human-readable Markdown reports, CSV leaderboards, and optional diagnostic charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from nmt.utils.io import atomic_write_text, ensure_dir
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """Renders per-run evaluation reports and cross-run comparison leaderboards."""

    @staticmethod
    def write_single_run_report(
        output_path: Path | str,
        run_id: str,
        split_name: str,
        metrics: dict[str, Any],
        error_analysis: dict[str, Any],
        efficiency: dict[str, Any] | None = None,
        significance: dict[str, Any] | None = None,
    ) -> Path:
        """Render a concise Markdown benchmark report (`report.md`) for one evaluation run."""
        lines: list[str] = [
            f"# Evaluation Report — `{run_id}` (`{split_name}`)",
            "",
            "## Corpus Metrics",
            "",
            "| Metric | Score |",
            "| :--- | ---: |",
            f"| Samples | {metrics.get('num_samples', 0)} |",
            f"| SacreBLEU | {metrics.get('bleu', 'N/A')} |",
            f"| chrF2++ | {metrics.get('chrf', 'N/A')} |",
            f"| TER (lower is better) | {metrics.get('ter', 'N/A')} |",
        ]
        if "bertscore_f1" in metrics:
            lines.append(f"| BERTScore F1 | {metrics['bertscore_f1']} |")
        if "comet" in metrics:
            lines.append(f"| COMET | {metrics['comet']} |")

        if metrics.get("bleu_signature"):
            lines.extend(["", f"- **SacreBLEU signature**: `{metrics['bleu_signature']}`"])

        if significance and "bleu" in significance:
            sig_b = significance["bleu"]
            sig_c = significance["chrf"]
            lines.extend(
                [
                    "",
                    "## Statistical Significance vs. Baseline (Paired Bootstrap)",
                    "",
                    "| Metric | Baseline | Candidate | Delta | 95% CI | p-value | Significant (p<0.05) |",
                    "| :--- | ---: | ---: | ---: | :---: | ---: | :---: |",
                    (
                        f"| BLEU | {sig_b['baseline']} | {sig_b['candidate']} | {sig_b['delta']:+.4f} "
                        f"| [{sig_b['ci_95_low']:+.4f}, {sig_b['ci_95_high']:+.4f}] "
                        f"| {sig_b['p_value']} | {'Yes' if sig_b['significant_at_0_05'] else 'No'} |"
                    ),
                    (
                        f"| chrF2++ | {sig_c['baseline']} | {sig_c['candidate']} | {sig_c['delta']:+.4f} "
                        f"| [{sig_c['ci_95_low']:+.4f}, {sig_c['ci_95_high']:+.4f}] "
                        f"| {sig_c['p_value']} | {'Yes' if sig_c['significant_at_0_05'] else 'No'} |"
                    ),
                ]
            )

        if efficiency and efficiency.get("num_profiled", 0) > 0:
            lines.extend(
                [
                    "",
                    "## Inference Efficiency Profile",
                    "",
                    f"- **Single-sentence latency**: p50 = `{efficiency.get('single_latency_ms_p50')} ms`, "
                    f"p95 = `{efficiency.get('single_latency_ms_p95')} ms`",
                    f"- **Batch throughput**: `{efficiency.get('batch_sentences_per_sec')} sent/s`, "
                    f"`{efficiency.get('batch_tokens_per_sec')} tok/s`",
                    f"- **Peak GPU VRAM**: `{efficiency.get('peak_gpu_vram_mb')} MB`",
                    f"- **Checkpoint disk size**: `{efficiency.get('checkpoint_disk_mb')} MB`",
                ]
            )

        buckets = error_analysis.get("length_buckets", {})
        if buckets:
            lines.extend(
                [
                    "",
                    "## Performance by Source Sentence Length",
                    "",
                    "| Length Bucket | Samples | BLEU | chrF2++ |",
                    "| :--- | ---: | ---: | ---: |",
                ]
            )
            for bucket_name, stats in buckets.items():
                lines.append(
                    f"| `{bucket_name}` | {stats['num_samples']} | {stats['bleu']} | {stats['chrf']} |"
                )

        heuristics = error_analysis.get("heuristic_error_counts", {})
        if heuristics:
            lines.extend(["", "## Heuristic Error Counts", ""])
            for err_type, count in sorted(heuristics.items()):
                lines.append(f"- `{err_type}`: **{count}**")

        worst = error_analysis.get("worst_samples", [])[:5]
        if worst:
            lines.extend(["", "## Sample Low-Scoring Predictions (Top 5)", ""])
            for sample in worst:
                lines.extend(
                    [
                        f"- **chrF2++ = {sample['sent_chrf']}** (flags: `{sample['error_flags']}`)",
                        f"  - EN: {sample['src_en']}",
                        f"  - REF: {sample['ref_vi']}",
                        f"  - HYP: {sample['hyp_vi']}",
                    ]
                )

        return atomic_write_text(output_path, "\n".join(lines) + "\n")

    @staticmethod
    def write_comparison_bundle(
        output_dir: Path | str,
        rows: list[dict[str, Any]],
        split_name: str,
        significance_notes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Path]:
        """Write `leaderboard.csv`, `comparison_report.md`, and optional matplotlib bar chart."""
        out_root = ensure_dir(output_dir)
        charts_dir = ensure_dir(out_root / "charts")

        df = pd.DataFrame(rows)
        if not df.empty and "bleu" in df.columns:
            df = df.sort_values(by="bleu", ascending=False, na_position="last").reset_index(drop=True)

        csv_path = out_root / "leaderboard.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")

        md_lines = [
            f"# Cross-Run Comparison Report (`{split_name}`)",
            "",
            "## Model Leaderboard",
            "",
        ]
        if df.empty:
            md_lines.append("_No evaluated runs matched the selection criteria._")
        else:
            headers = list(df.columns)
            md_lines.append("| " + " | ".join(headers) + " |")
            md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for _, row in df.iterrows():
                vals = [str(row[h]) if pd.notna(row[h]) else "N/A" for h in headers]
                md_lines.append("| " + " | ".join(vals) + " |")

        if significance_notes:
            md_lines.extend(["", "## Pairwise Significance vs. Baseline", ""])
            for note in significance_notes:
                md_lines.append(
                    f"- **`{note['candidate_run_id']}` vs. `{note['baseline_run_id']}`**: "
                    f"ΔBLEU = `{note['bleu']['delta']:+.4f}` (p={note['bleu']['p_value']}), "
                    f"ΔchrF2++ = `{note['chrf']['delta']:+.4f}` (p={note['chrf']['p_value']})"
                )

        md_path = atomic_write_text(out_root / "comparison_report.md", "\n".join(md_lines) + "\n")
        artifacts: dict[str, Path] = {"leaderboard_csv": csv_path, "report_md": md_path}

        # Optional matplotlib chart if installed
        if not df.empty and "bleu" in df.columns and "run_id" in df.columns:
            try:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(figsize=(9, 4.5))
                plot_df = df.dropna(subset=["bleu"])
                if not plot_df.empty:
                    ax.barh(plot_df["run_id"], plot_df["bleu"])
                    ax.set_xlabel("SacreBLEU")
                    ax.set_title(f"En-Vi NMT Comparison ({split_name})")
                    ax.invert_yaxis()
                    fig.tight_layout()
                    chart_path = charts_dir / "bleu_comparison.png"
                    fig.savefig(chart_path, dpi=150)
                    plt.close(fig)
                    artifacts["bleu_chart"] = chart_path
            except ImportError:
                logger.debug("Skipping comparison chart: matplotlib is not installed.")

        return artifacts
