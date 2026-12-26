import argparse
import os

from illustrations import (
    _visualize_rolling_buffer_plot,
    _visualize_sliding_window,
    _visualize_swa,
)


def main():
    parser = argparse.ArgumentParser(description="Generate Mistral visualizations")
    parser.add_argument(
        "--all", action="store_true", help="Generate all visualizations"
    )
    parser.add_argument(
        "--rolling-buffer",
        action="store_true",
        help="Generate rolling buffer visualization",
    )
    parser.add_argument(
        "--sliding-window",
        action="store_true",
        help="Generate sliding window evolution visualization",
    )
    parser.add_argument(
        "--sliding-window-attention",
        action="store_true",
        help="Generate sliding window attention visualization",
    )
    parser.add_argument(
        "--output-dir",
        default="illustrations",
        help="Folder the images are written to (default: %(default)s)",
    )

    args = parser.parse_args()

    if not (
        args.all
        or args.rolling_buffer
        or args.sliding_window
        or args.sliding_window_attention
    ):
        parser.print_help()
        return

    os.makedirs(args.output_dir, exist_ok=True)

    if args.all or args.rolling_buffer:
        _visualize_rolling_buffer_plot.main(args.output_dir)

    if args.all or args.sliding_window:
        _visualize_sliding_window.main(args.output_dir)

    if args.all or args.sliding_window_attention:
        _visualize_swa.main(args.output_dir)


if __name__ == "__main__":
    main()
