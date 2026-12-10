"""Train IMUEncoderDecoder on UtterancesDataset; run this file with --help for options."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def parse_args(argv=None):
    """Define this experiment's command-line options and defaults."""
    parser = argparse.ArgumentParser(description="Masked IMU pretraining, text fine-tuning, then test WER")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10, help="Text fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--mask-ratio", type=float, default=0.3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-sensor-steps", type=int, default=2048)
    parser.add_argument("--max-text-steps", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--hz", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--max-samples", type=int, help="Limit each split for a smoke run")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.hz, args.num_layers, args.nhead,
           args.hidden_dim, args.max_sensor_steps, args.max_text_steps, args.max_new_tokens) < 1:
        parser.error("Epochs, batch size, dimensions, and sequence limits must be positive")
    if args.pretrain_epochs < 0 or args.num_workers < 0:
        parser.error("Pretraining epochs and worker count cannot be negative")
    if args.hidden_dim % args.nhead:
        parser.error("hidden-dim must be divisible by nhead")
    if not 0 < args.mask_ratio <= 1 or not 0 <= args.dropout < 1:
        parser.error("mask-ratio must be in (0, 1] and dropout in [0, 1)")
    if args.max_new_tokens > args.max_text_steps:
        parser.error("max-new-tokens cannot exceed max-text-steps")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("max-samples must be positive")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        parser.error("learning-rate and grad-clip must be positive; weight-decay cannot be negative")

    return args


def main(argv=None):
    args = parse_args(argv)

    from src.datasets.mmcsg import UtterancesDataset
    from src.models.imu_encoder_decoder import IMUEncoderDecoder
    from src.utils.seq2seq_experiment import run_seq2seq_experiment

    # Choose the dataset and model for this experiment here.
    dataset_class = UtterancesDataset
    model_class = IMUEncoderDecoder
    return run_seq2seq_experiment(dataset_class, model_class, __file__, args)


if __name__ == "__main__":
    main()
