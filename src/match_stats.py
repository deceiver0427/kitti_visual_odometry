import numpy as np


def summarize_pair_stats(pair_stats):
    if not pair_stats:
        return {
            "attempted_pairs": 0,
            "successful_pairs": 0,
            "failed_pairs": 0,
            "success_rate": 0.0,
            "mean_good_matches": 0.0,
            "mean_inliers": 0.0,
            "mean_inlier_ratio_successful": 0.0,
        }

    attempted_pairs = len(pair_stats)
    successful = [stat for stat in pair_stats if stat.get("success")]
    good_matches = np.asarray([stat.get("good_matches", 0) for stat in pair_stats], dtype=float)
    inliers = np.asarray([stat.get("inliers", 0) for stat in pair_stats], dtype=float)
    successful_ratios = [
        stat.get("inliers", 0) / stat["good_matches"]
        for stat in successful
        if stat.get("good_matches", 0) > 0
    ]

    successful_pairs = len(successful)
    return {
        "attempted_pairs": attempted_pairs,
        "successful_pairs": successful_pairs,
        "failed_pairs": attempted_pairs - successful_pairs,
        "success_rate": float(successful_pairs / attempted_pairs),
        "mean_good_matches": float(np.mean(good_matches)),
        "mean_inliers": float(np.mean(inliers)),
        "mean_inlier_ratio_successful": float(np.mean(successful_ratios)) if successful_ratios else 0.0,
    }
