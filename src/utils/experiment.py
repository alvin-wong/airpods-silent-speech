"""Shared command-line training and result persistence for IMU datasets."""

from pathlib import Path

from src.utils.performance import PerformanceReport
from src.utils.results import save_results
from src.utils.training import train_and_benchmark


PROJECT_DIR = Path(__file__).resolve().parents[2]


def run_experiment(dataset_class, model_class, experiment_file, args):

    performance = PerformanceReport(args.device)
    dataset = dataset_class(data_dir=args.data_dir, hz=args.hz, split_seed=args.seed)
    datasets = {split: dataset.for_split(split, args.max_samples)
                for split in ("train", "val", "test")}
    for split, view in datasets.items():
        if not len(view):
            raise ValueError(f"Empty {split} split")
    train, val, test = (datasets[split] for split in ("train", "val", "test"))
    print(f"Utterances: train={len(train)}, val={len(val)}, test={len(test)}; excluded={len(train.excluded)}")
    model, results = train_and_benchmark(
        train, val, test_data=test if args.evaluate_test else None, model_class=model_class,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim, num_workers=args.num_workers, seed=args.seed, device=args.device,
    )
    results["performance"] = performance.finish(
        model, test if args.evaluate_test else None,
        lambda model, acc, gyro, lengths: model(acc, gyro, lengths).argmax(dim=-1),
        batch_size=args.batch_size,
    )
    sample = train[0]
    config = {**vars(args), "data_dir": str(train.data_dir.resolve()),
              "dataset_class": dataset_class.__name__, "model_class": model_class.__name__, "vocab_size": train.vocab_size,
              "input_channels": sum(sample[s].shape[-1] for s in ("accelerometer", "gyroscope")),
              "device": str(next(model.parameters()).device), "weight_decay": 0.01, "grad_clip": 1.0,
              "dataset_config": train.data_config,
              "split_sizes": {split: len(dataset) for split, dataset in datasets.items()}}
    script = Path(experiment_file)
    output_dir = save_results(PROJECT_DIR / "results" / script.parent.name / script.stem,
                              model, results, config, train)
    manifest = train.manifest.copy()
    used_ids = {i for dataset in datasets.values() for i in dataset.utterances["sample_id"]}
    manifest["selected_for_run"] = manifest["sample_id"].isin(used_ids)
    manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    train.excluded.to_csv(output_dir / "excluded_utterances.csv", index=False)
    print(f"Saved results to {output_dir}")
    return model, results
