import argparse
from pathlib import Path

import pandas as pd

from src import config, run_pipeline


def metrics_to_row(matcher_name, metrics_df):
    row = {"matcher": matcher_name}
    for _, record in metrics_df.iterrows():
        row[record["metric"]] = record["value"]
    return row


def _set_output_dirs(output_root, matcher_name):
    output_dir = Path(output_root) / matcher_name
    config.FIGURE_DIR = output_dir / "figures"
    config.TABLE_DIR = output_dir / "tables"
    config.REPORT_DIR = output_dir / "reports"


def run_comparison(matchers, sequence, camera, data_root, max_frames, min_matches, output_root):
    original_dirs = (config.FIGURE_DIR, config.TABLE_DIR, config.REPORT_DIR)
    rows = []
    try:
        for matcher_name in matchers:
            _set_output_dirs(output_root, matcher_name)
            metrics_df = run_pipeline.run(
                sequence=sequence,
                camera=camera,
                data_root=data_root,
                max_frames=max_frames,
                min_matches=min_matches,
                matcher_name=matcher_name,
            )
            rows.append(metrics_to_row(matcher_name, metrics_df))
    finally:
        config.FIGURE_DIR, config.TABLE_DIR, config.REPORT_DIR = original_dirs

    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "matcher_comparison.csv", index=False)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description="Compare feature matchers on the KITTI VO pipeline.")
    parser.add_argument(
        "--matchers",
        nargs="+",
        default=["orb", "lightglue"],
        help="Matchers to compare, e.g. orb lightglue.",
    )
    parser.add_argument("--sequence", default=config.DEFAULT_SEQUENCE)
    parser.add_argument("--camera", default=config.DEFAULT_CAMERA)
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--min-matches", type=int, default=config.MIN_MATCH_COUNT)
    parser.add_argument("--output-root", type=Path, default=config.OUTPUT_DIR / "matcher_comparison")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    summary = run_comparison(
        matchers=args.matchers,
        sequence=args.sequence,
        camera=args.camera,
        data_root=args.data_root,
        max_frames=args.max_frames,
        min_matches=args.min_matches,
        output_root=args.output_root,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
