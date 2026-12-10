"""Train IMUConvEncoder on UtterancesDataset; run this file with --help for options."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def parse_args(argv=None):
    """Define this experiment's command-line options and defaults."""
    parser = argparse.ArgumentParser(description="Train an IMU conv encoder")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--hz", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--evaluate-test", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate the test split after training (default: enabled)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit each split for a smoke run; vocabulary/splits remain fixed.")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.hz) < 1:
        parser.error("epochs, batch-size, and hz must be positive")
    if args.hidden_dim < 4 or args.hidden_dim % 4:
        parser.error("hidden-dim must be a positive multiple of 4")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("max-samples must be positive")

    return args


def main(argv=None):
    args = parse_args(argv)

    from src.datasets.mmcsg import UtterancesDataset
    from src.models.imu_conv_encoder import IMUConvEncoder
    from src.utils.experiment import run_experiment

    # Choose the dataset and model for this experiment here.
    dataset_class = UtterancesDataset
    model_class = IMUConvEncoder
    return run_experiment(dataset_class, model_class, __file__, args)


if __name__ == "__main__":
    main()
