"""Persist experiment metrics and a reloadable model checkpoint."""

import json
from pathlib import Path

import torch


def save_results(output_dir, model, results, config, vocabulary):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.save({
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "id_to_word": vocabulary.id_to_word,
        "config": config,
    }, output_dir / "model.pt")
    return output_dir
