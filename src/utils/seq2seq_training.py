"""Dataset-independent masked IMU pretraining and autoregressive text training."""

from contextlib import nullcontext

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.models.imu_encoder_decoder import IMUEncoderDecoder
from src.utils.training import word_errors


def run_seq2seq_epoch(model, loader, vocabulary, device, *, objective="text",
                      optimizer=None, mask_ratio=0.3, grad_clip=1.0,
                      generate=False, max_new_tokens=64, seed=42):
    device = torch.device(device)
    training = optimizer is not None
    model.train(training)
    total_loss = total_weight = errors = words = 0
    predictions = []
    if objective not in ("text", "reconstruction"):
        raise ValueError("objective must be text or reconstruction")
    # Keep validation masks fixed without changing the training RNG stream.
    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    context = torch.random.fork_rng(devices=rng_devices) if not training and objective == "reconstruction" else nullcontext()
    with context, torch.set_grad_enabled(training):
        if not training and objective == "reconstruction":
            torch.manual_seed(seed)
        for batch in loader:
            acc, gyro = (batch[s].to(device) for s in ("accelerometer", "gyroscope"))
            lengths = torch.tensor([m["imu_length"] for m in batch["metadata"]], device=device)
            if objective == "reconstruction":
                output = model.masked_reconstruction(acc, gyro, lengths, mask_ratio)
                loss = output["loss"]
                weight = int(output["mask"].sum()) * (acc.shape[-1] + gyro.shape[-1])
            else:
                inputs, targets = model.prepare_text_batch([
                    vocabulary.encode_text(m["text"]) for m in batch["metadata"]
                ])
                logits = model(acc, gyro, lengths, inputs)
                loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=model.pad_id)
                weight = int(targets.ne(model.pad_id).sum())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {objective} loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.item() * weight
            total_weight += weight
            if generate:
                ids = model.generate(acc, gyro, lengths, max_new_tokens=max_new_tokens).cpu().tolist()
                for metadata, sequence in zip(batch["metadata"], ids):
                    decoded = []
                    for token in sequence:
                        if token == model.eos_id:
                            break
                        if token not in (model.pad_id, model.bos_id):
                            decoded.append(vocabulary.id_to_word[token])
                    reference = metadata["text"].lower().split()
                    errors += word_errors(reference, decoded)
                    words += len(reference)
                    predictions.append({"sample_id": metadata["sample_id"],
                                        "reference": metadata["text"], "prediction": " ".join(decoded)})
    if not total_weight:
        raise ValueError("Cannot evaluate an empty loader")
    metrics = {"loss": total_loss / total_weight}
    if generate:
        metrics.update(wer=errors / max(words, 1), predictions=predictions)
    return metrics


def train_seq2seq(train, val, test, *, model_kwargs, pretrain_epochs=5, epochs=10,
                  batch_size=16, learning_rate=0.0005, weight_decay=0.01,
                  mask_ratio=0.3, grad_clip=1.0, num_workers=0, seed=42,
                  device=None, max_new_tokens=64, model_class=IMUEncoderDecoder):
    """Select each stage's checkpoint by validation loss; test only at the end."""
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model_class(**model_kwargs).to(device)
    loaders = {name: DataLoader(data, batch_size=batch_size, shuffle=name == "train",
                               collate_fn=data.collate_fn, num_workers=num_workers)
               for name, data in (("train", train), ("val", val), ("test", test))}
    results = {}
    pretrained_state = None
    for stage, count, objective in (("pretraining", pretrain_epochs, "reconstruction"),
                                    ("finetuning", epochs, "text")):
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        best_loss, best_epoch, best_state = float("inf"), 0, None
        history = []
        for epoch in range(1, count + 1):
            kwargs = dict(objective=objective, mask_ratio=mask_ratio, grad_clip=grad_clip, seed=seed)
            training = run_seq2seq_epoch(model, loaders["train"], train, device, optimizer=optimizer, **kwargs)
            validation = run_seq2seq_epoch(model, loaders["val"], train, device, **kwargs)
            history.append({"epoch": epoch, "train_loss": training["loss"], "val_loss": validation["loss"]})
            print(f"{stage} {epoch}/{count}: train={training['loss']:.4f}, val={validation['loss']:.4f}")
            if validation["loss"] < best_loss:
                best_loss, best_epoch = validation["loss"], epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
        results[stage] = {"history": history, "best_epoch": best_epoch,
                          "best_val_loss": best_loss if best_state is not None else None}
        if stage == "pretraining":
            pretrained_state = best_state
    for split in ("val", "test"):
        results[split] = run_seq2seq_epoch(
            model, loaders[split], train, device, generate=True, max_new_tokens=max_new_tokens,
        )
        print(f"{split}: loss={results[split]['loss']:.4f}, WER={results[split]['wer']:.1%}")
    model.eval()
    return model, results, pretrained_state
