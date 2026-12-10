"""Shared CLI for two-stage IMU encoder-decoder experiments."""

from pathlib import Path

import torch

from src.utils.performance import PerformanceReport
from src.utils.results import save_results
from src.utils.seq2seq_training import train_seq2seq

PROJECT_DIR = Path(__file__).resolve().parents[2]


def run_seq2seq_experiment(dataset_class, model_class, experiment_file, args):

    performance = PerformanceReport(args.device)
    dataset = dataset_class(data_dir=args.data_dir, hz=args.hz, split_seed=args.seed)
    splits = {name: dataset.for_split(name, args.max_samples) for name in ("train", "val", "test")}
    if any(not len(data) for data in splits.values()):
        raise ValueError("Every split must contain at least one example")
    train, val, test = (splits[name] for name in ("train", "val", "test"))
    sample = train[0]
    model_kwargs = dict(
        vocab_size=train.vocab_size,
        input_channels=sum(sample[s].shape[-1] for s in ("accelerometer", "gyroscope")),
        hidden_dim=args.hidden_dim, nhead=args.nhead, num_layers=args.num_layers,
        dropout=args.dropout, max_sensor_steps=args.max_sensor_steps, max_text_steps=args.max_text_steps,
    )
    print("Utterances: " + ", ".join(f"{name}={len(data)}" for name, data in splits.items()))
    model, results, pretrained_state = train_seq2seq(
        train, val, test, model_class=model_class, model_kwargs=model_kwargs, pretrain_epochs=args.pretrain_epochs,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, mask_ratio=args.mask_ratio, grad_clip=args.grad_clip,
        num_workers=args.num_workers, seed=args.seed, device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
    results["performance"] = performance.finish(
        model, test,
        lambda model, acc, gyro, lengths: model.generate(
            acc, gyro, lengths, max_new_tokens=args.max_new_tokens),
        batch_size=args.batch_size,
    )
    config = {**vars(args), "data_dir": str(train.data_dir.resolve()),
              "dataset_class": dataset_class.__name__, "dataset_config": train.data_config,
              "model_class": model_class.__name__, "model_kwargs": model_kwargs,
              "device": str(next(model.parameters()).device),
              "special_tokens": {"pad_id": model.pad_id, "bos_id": model.bos_id, "eos_id": model.eos_id},
              "split_sizes": {name: len(data) for name, data in splits.items()}}
    # Include the dataset directory so identically named scripts cannot collide.
    script = Path(experiment_file)
    output = PROJECT_DIR / "results" / script.parent.name / script.stem
    save_results(output, model, results, config, train)
    if pretrained_state is not None:
        torch.save({"model_state_dict": pretrained_state, "id_to_word": train.id_to_word,
                    "config": config}, output / "pretrained_model.pt")
    manifest = dataset.manifest.copy()
    selected = {i for data in splits.values() for i in data.utterances["sample_id"]}
    manifest["selected_for_run"] = manifest["sample_id"].isin(selected)
    manifest.to_csv(output / "split_manifest.csv", index=False)
    dataset.excluded.to_csv(output / "excluded_utterances.csv", index=False)
    print(f"Saved results to {output}")
    return model, results
