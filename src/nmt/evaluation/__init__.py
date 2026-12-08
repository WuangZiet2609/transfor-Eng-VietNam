"""Offline evaluation suite: metrics, significance testing, error analysis, profiling, and reports."""

from nmt.evaluation.error_analysis import ErrorAnalyzer
from nmt.evaluation.evaluator import BenchmarkEvaluator
from nmt.evaluation.metrics import compute_corpus_metrics, compute_sentence_chrf
from nmt.evaluation.profiler import LatencyProfiler
from nmt.evaluation.reporter import ReportGenerator
from nmt.evaluation.significance import run_paired_bootstrap_test

__all__ = [
    "BenchmarkEvaluator",
    "ErrorAnalyzer",
    "LatencyProfiler",
    "ReportGenerator",
    "compute_corpus_metrics",
    "compute_sentence_chrf",
    "run_paired_bootstrap_test",
]
