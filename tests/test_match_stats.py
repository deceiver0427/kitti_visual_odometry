import numpy as np

from src.match_stats import summarize_pair_stats


def test_summarize_pair_stats_counts_success_and_match_quality():
    stats = [
        {"good_matches": 120, "inliers": 90, "success": True},
        {"good_matches": 30, "inliers": 0, "success": False},
    ]

    summary = summarize_pair_stats(stats)

    assert summary["attempted_pairs"] == 2
    assert summary["successful_pairs"] == 1
    assert summary["failed_pairs"] == 1
    assert summary["success_rate"] == 0.5
    assert summary["mean_good_matches"] == 75.0
    assert summary["mean_inliers"] == 45.0
    np.testing.assert_allclose(summary["mean_inlier_ratio_successful"], 0.75)


def test_summarize_pair_stats_returns_zero_summary_for_empty_input():
    summary = summarize_pair_stats([])

    assert summary == {
        "attempted_pairs": 0,
        "successful_pairs": 0,
        "failed_pairs": 0,
        "success_rate": 0.0,
        "mean_good_matches": 0.0,
        "mean_inliers": 0.0,
        "mean_inlier_ratio_successful": 0.0,
    }
