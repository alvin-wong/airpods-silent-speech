"""Shared CTC training and evaluation helpers for IMU datasets."""

import torch
from copy import deepcopy
from torch.utils.data import DataLoader

from src.models.imu_conv_encoder import IMUConvEncoder


def word_errors(reference, prediction):
    # Minimum number of word insertions, deletions, and substitutions.
    previous = list(range(len(prediction) + 1))
    for i, reference_word in enumerate(reference, start=1):
        current = [i]
        for j, predicted_word in enumerate(prediction, start=1):
            substitution = previous[j - 1] + (reference_word != predicted_word)
            deletion = previous[j] + 1
            insertion = current[j - 1] + 1
            current.append(min(substitution, deletion, insertion))
        previous = current
    return previous[-1]


def run_epoch(model, loader, vocabulary, device, optimizer=None, grad_clip=1.0):
    training = optimizer is not None
    model.train(training)
    criterion = torch.nn.CTCLoss(blank=0)
    total_loss = 0.0
    total_examples = 0
    total_errors = 0
    total_words = 0
    predictions = []

    with torch.set_grad_enabled(training):
        for batch in loader:
            accelerometer = batch["accelerometer"].to(device)
            gyroscope = batch["gyroscope"].to(device)
            lengths = []
            targets = []
            target_lengths = []
            for metadata in batch["metadata"]:
                lengths.append(metadata["imu_length"])
                tokens = vocabulary.encode_text(metadata["text"])
                targets.append(tokens)
                target_lengths.append(len(tokens))

            lengths = torch.tensor(lengths, dtype=torch.long)
            target_lengths = torch.tensor(target_lengths, dtype=torch.long)
            targets = torch.cat(targets).to(device)
            log_probs = model(accelerometer, gyroscope, lengths)
            loss = criterion(log_probs, targets, lengths, target_lengths)

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            batch_size = len(batch["metadata"])
            total_loss += loss.item() * batch_size
            total_examples += batch_size

            if not training:
                predicted_ids = log_probs.argmax(dim=-1).transpose(0, 1).cpu()
                for i, metadata in enumerate(batch["metadata"]):
                    # Merge repeats before removing the CTC blank.
                    ids = predicted_ids[i, :lengths[i]].unique_consecutive().tolist()
                    words = []
                    for token_id in ids:
                        if token_id != 0:
                            words.append(vocabulary.id_to_word[token_id])
                    reference = metadata["text"].lower().split()
                    total_errors += word_errors(reference, words)
                    total_words += len(reference)
                    predictions.append({
                        "reference": metadata["text"],
                        "prediction": " ".join(words),
                    })

    metrics = {"loss": total_loss / total_examples}
    if not training:
        metrics["wer"] = total_errors / total_words
        metrics["predictions"] = predictions
    return metrics


def train_and_benchmark(
    train_data,
    val_data,
    test_data=None,
    epochs=10,
    batch_size=16,
    learning_rate=0.001,
    weight_decay=0.01,
    hidden_dim=64,
    grad_clip=1.0,
    num_workers=0,
    seed=42,
    device=None,
    model_class=IMUConvEncoder,
):
    torch.manual_seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        collate_fn=train_data.collate_fn, num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size,
        collate_fn=val_data.collate_fn, num_workers=num_workers,
    )
    sample = train_data[0]
    input_channels = sample["accelerometer"].shape[-1] + sample["gyroscope"].shape[-1]
    model = model_class(
        vocab_size=train_data.vocab_size,
        input_channels=input_channels,
        hidden_dim=hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay,
    )
    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    history = []

    for epoch in range(1, epochs + 1):
        training = run_epoch(model, train_loader, train_data, device, optimizer, grad_clip)
        validation = run_epoch(model, val_loader, train_data, device)
        history.append({
            "epoch": epoch,
            "train_loss": training["loss"],
            "val_loss": validation["loss"],
            "val_wer": validation["wer"],
        })
        print(
            f"Epoch {epoch}: train loss {training['loss']:.4f}, "
            f"val loss {validation['loss']:.4f}, val WER {validation['wer']:.1%}"
        )
        if validation["loss"] < best_val_loss:
            best_val_loss = validation["loss"]
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    results = {"history": history, "best_val_loss": best_val_loss}
    if test_data is not None:
        test_loader = DataLoader(
            test_data, batch_size=batch_size,
            collate_fn=test_data.collate_fn, num_workers=num_workers,
        )
        results["test"] = run_epoch(model, test_loader, train_data, device)
        print(f"Test WER: {results['test']['wer']:.1%}")

    return model, results
