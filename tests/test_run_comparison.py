import pandas as pd

from src.run_comparison import metrics_to_row, run_comparison


def test_metrics_to_row_converts_long_metrics_to_one_matcher_row():
    metrics_df = pd.DataFrame(
        [
            ("relative_rmse_m", 0.2),
            ("failed_pairs", 0),
            ("mean_good_matches", 100),
        ],
        columns=["metric", "value"],
    )

    row = metrics_to_row("orb", metrics_df)

    assert row == {
        "matcher": "orb",
        "relative_rmse_m": 0.2,
        "failed_pairs": 0,
        "mean_good_matches": 100,
    }


def test_run_comparison_writes_summary_csv(monkeypatch, tmp_path):
    calls = []

    def fake_run(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame(
            [
                ("relative_rmse_m", 0.2 if kwargs["matcher_name"] == "orb" else 0.1),
                ("failed_pairs", 0),
            ],
            columns=["metric", "value"],
        )

    from src import run_comparison as module

    monkeypatch.setattr(module.run_pipeline, "run", fake_run)

    summary = run_comparison(
        matchers=["orb", "lightglue"],
        sequence="00",
        camera="P0",
        data_root=tmp_path / "data",
        max_frames=2,
        min_matches=10,
        output_root=tmp_path / "outputs",
    )

    assert [call["matcher_name"] for call in calls] == ["orb", "lightglue"]
    assert list(summary["matcher"]) == ["orb", "lightglue"]
    assert (tmp_path / "outputs" / "matcher_comparison.csv").exists()
