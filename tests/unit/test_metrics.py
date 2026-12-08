"""Unit tests for SacreBLEU, chrF2++, TER, paired bootstrap significance, and error slicing."""

from __future__ import annotations

from nmt.config.schemas import EvalConfig
from nmt.evaluation.error_analysis import ErrorAnalyzer
from nmt.evaluation.metrics import compute_corpus_metrics, compute_sentence_chrf
from nmt.evaluation.significance import run_paired_bootstrap_test


def test_corpus_metrics_perfect_vs_imperfect() -> None:
    refs = [
        "Trí tuệ nhân tạo đang thay đổi thế giới.",
        "Hôm nay thời tiết rất đẹp.",
    ]
    perfect = compute_corpus_metrics(refs, refs)
    assert perfect["bleu"] > 99.0
    assert perfect["chrf"] > 99.0
    assert perfect["ter"] == 0.0
    assert "tok:13a" in perfect["bleu_signature"]

    imperfect = compute_corpus_metrics(
        ["Trí tuệ nhân tạo thay đổi thế giới.", "Thời tiết hôm nay không đẹp."],
        refs,
    )
    assert 0.0 < imperfect["bleu"] < perfect["bleu"]
    assert compute_sentence_chrf(refs[0], refs[0]) > 99.0


def test_paired_bootstrap_detects_clear_improvement() -> None:
    refs = [
        "Xin chào thế giới hôm nay.",
        "Dịch máy giúp mọi người giao tiếp tốt hơn.",
        "Trí tuệ nhân tạo đang phát triển rất nhanh.",
        "Việt Nam có nền ẩm thực vô cùng phong phú.",
        "Học ngoại ngữ cần sự kiên trì hằng ngày.",
        "Tập dữ liệu chất lượng cao giúp cải thiện mô hình.",
    ]
    baseline = ["sai hoàn toàn"] * len(refs)
    candidate = list(refs)

    sig = run_paired_bootstrap_test(baseline, candidate, refs, n_resamples=200, seed=42)
    assert sig["bleu"]["delta"] > 50.0
    assert sig["bleu"]["significant_at_0_05"] is True
    assert sig["chrf"]["significant_at_0_05"] is True


def test_error_analyzer_flags_copy_and_buckets_lengths() -> None:
    analyzer = ErrorAnalyzer(EvalConfig(error_top_k=2))
    sources = [
        "Short text here.",
        "This untranslated sentence remains completely in English.",
    ]
    refs = [
        "Văn bản ngắn ở đây.",
        "Câu chưa dịch này vẫn hoàn toàn bằng tiếng Anh.",
    ]
    hyps = [
        "Văn bản ngắn ở đây.",
        "This untranslated sentence remains completely in English.",
    ]
    report = analyzer.analyze(sources=sources, references=refs, hypotheses=hyps, domains=["a", "b"])
    assert report["length_buckets"]["short_1_10"]["num_samples"] == 2
    assert report["heuristic_error_counts"].get("untranslated_copy", 0) == 1
    assert report["worst_samples"][0]["index"] == 1
