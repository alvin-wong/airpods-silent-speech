# AirPods Silent Speech

This is the repo for Alvin Wong's Stony Brook CSE516 Final Project. The project's main goal is collecting IMU data from COTS devices and using it for predicting the words a human speaks either silent or out loud.

- `src/data_collection/` — Flashcards and a Qt interface for recording data.
- `src/datasets/` — Load and prepare the collected data and MMCSG dataset, including train/validation/test splits.
- `src/models/` — Two models: a convolutional transformer encoder trained with CTC, and a transformer encoder-decoder with masked sensor pretraining.
- `src/experiments/` — Scripts to run each model on each dataset.
- `src/utils/` — Shared training, evaluation, performance measurement, and result saving.
- `src/notebooks/` — Data exploration and pilot experiments.
- `data/` — Local datasets.
- `results/` — Saved models, metrics, and experiment settings.
- `papers/` — Reference papers.

Experiments are grouped into `data_collection_exps/` and `mmcsg_exps/`. Each contains `conv_encoder_exp.py` and `encoder_decoder_exp.py`.

From the repository root, see a script's options with:

```bash
python src/experiments/data_collection_exps/conv_encoder_exp.py --help
```
