"""Small transformer for masked IMU pretraining, then autoregressive words.

Pass dataset.vocab_size to the constructor. Existing word IDs are preserved;
ID 0 (the CTC blank) becomes padding, and BOS/EOS are appended automatically.
Both datasets supply accelerometer/gyroscope [batch, time, channels] and
unpadded lengths [batch]. Reconstruction is in the dataset's sensor units.

Pretrain:
    loss = model.masked_reconstruction(acc, gyro, lengths)["loss"]
Finetune (targets are dataset.encode_text(...) tensors):
    inputs, targets = model.prepare_text_batch(token_sequences)
    logits = model(acc, gyro, lengths, inputs)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=0)
Generate:
    ids = model.generate(acc, gyro, lengths)  # BOS excluded; EOS/padding included

The existing CTC training utilities are not used for these objectives.
"""

import torch
from torch import nn
from torch.nn import functional as F


class IMUEncoderDecoder(nn.Module):
    def __init__(self, vocab_size, input_channels=6, hidden_dim=64, nhead=4,
                 num_layers=2, dropout=0.1, max_sensor_steps=2048,
                 max_text_steps=256):
        super().__init__()
        self.pad_id = 0
        self.bos_id, self.eos_id = vocab_size, vocab_size + 1
        self.vocab_size = vocab_size + 2
        self.sensor_projection = nn.Linear(input_channels, hidden_dim)
        self.sensor_positions = nn.Embedding(max_sensor_steps, hidden_dim)
        self.text_positions = nn.Embedding(max_text_steps, hidden_dim)
        self.tokens = nn.Embedding(self.vocab_size, hidden_dim, padding_idx=self.pad_id)
        self.mask_token = nn.Parameter(torch.zeros(hidden_dim))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            hidden_dim, nhead, hidden_dim * 2, dropout, batch_first=True,
        ), num_layers)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            hidden_dim, nhead, hidden_dim * 2, dropout, batch_first=True,
        ), num_layers)
        self.reconstruction = nn.Linear(hidden_dim, input_channels)
        self.output = nn.Linear(hidden_dim, self.vocab_size)

    def _encode(self, accelerometer, gyroscope, lengths, mask=None):
        sensors = torch.cat([accelerometer, gyroscope], dim=-1)
        lengths = torch.as_tensor(lengths, device=sensors.device)
        if lengths.shape != (sensors.shape[0],) or (lengths <= 0).any() or (lengths > sensors.shape[1]).any():
            raise ValueError("lengths must contain one positive, valid length per example")
        if sensors.shape[1] > self.sensor_positions.num_embeddings:
            raise ValueError("Sensor sequence exceeds max_sensor_steps")
        positions = torch.arange(sensors.shape[1], device=sensors.device)
        padding = positions.unsqueeze(0) >= lengths.unsqueeze(1)
        x = self.sensor_projection(sensors)
        if mask is not None:
            x = torch.where(mask.unsqueeze(-1), self.mask_token, x)
        x = x + self.sensor_positions(positions)
        return self.encoder(x, src_key_padding_mask=padding), padding

    def masked_reconstruction(self, accelerometer, gyroscope, lengths, mask_ratio=0.3):
        """Hide whole timesteps; return MSE on hidden, nonpadding values only.

        This pretrains the sensor encoder and reconstruction head. The text
        decoder learns later from paired IMU/text via teacher forcing.
        """
        if not 0 < mask_ratio <= 1:
            raise ValueError("mask_ratio must be in (0, 1]")
        sensors = torch.cat([accelerometer, gyroscope], dim=-1)
        lengths = torch.as_tensor(lengths, device=sensors.device)
        valid = torch.arange(sensors.shape[1], device=sensors.device)[None, :] < lengths[:, None]
        mask = (torch.rand(valid.shape, device=sensors.device) < mask_ratio) & valid
        # Guarantee supervision even for short utterances or low mask ratios.
        first_valid = torch.zeros_like(mask)
        first_valid[:, 0] = True
        mask = mask | (first_valid & ~mask.any(dim=1, keepdim=True))
        memory, _ = self._encode(accelerometer, gyroscope, lengths, mask)
        predictions = self.reconstruction(memory)
        loss = F.mse_loss(predictions[mask], sensors[mask])
        return {"loss": loss, "predictions": predictions, "mask": mask}

    def prepare_text_batch(self, token_sequences):
        """Turn dataset word IDs into shifted BOS/text and text/EOS batches."""
        device = self.tokens.weight.device
        sequences = [torch.as_tensor(ids, dtype=torch.long, device=device) for ids in token_sequences]
        inputs = [torch.cat([ids.new_tensor([self.bos_id]), ids]) for ids in sequences]
        targets = [torch.cat([ids, ids.new_tensor([self.eos_id])]) for ids in sequences]
        return (nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=self.pad_id),
                nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=self.pad_id))

    def _decode(self, memory, padding, input_ids):
        if input_ids.shape[1] > self.text_positions.num_embeddings:
            raise ValueError("Text sequence exceeds max_text_steps")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.tokens(input_ids) + self.text_positions(positions)
        causal = torch.ones((len(positions), len(positions)), dtype=torch.bool,
                            device=input_ids.device).triu(1)
        x = self.decoder(x, memory, tgt_mask=causal,
                         tgt_key_padding_mask=input_ids.eq(self.pad_id),
                         memory_key_padding_mask=padding)
        return self.output(x)

    def forward(self, accelerometer, gyroscope, lengths, input_ids):
        """Teacher-forced logits [batch, text_steps, vocab_size + 2]."""
        memory, padding = self._encode(accelerometer, gyroscope, lengths)
        return self._decode(memory, padding, input_ids)

    @torch.no_grad()
    def generate(self, accelerometer, gyroscope, lengths, max_new_tokens=64):
        """Greedy autoregressive decoding, ending each example at EOS.

        Returns [batch, generated_steps], including EOS followed by padding
        for examples that finish early. May reach the limit without EOS.
        """
        if not 1 <= max_new_tokens <= self.text_positions.num_embeddings:
            raise ValueError("max_new_tokens must be between 1 and max_text_steps")
        was_training = self.training
        self.eval()
        try:
            memory, padding = self._encode(accelerometer, gyroscope, lengths)
            ids = torch.full((memory.shape[0], 1), self.bos_id, dtype=torch.long, device=memory.device)
            finished = torch.zeros(memory.shape[0], dtype=torch.bool, device=memory.device)
            for _ in range(max_new_tokens):
                logits = self._decode(memory, padding, ids)[:, -1].clone()
                logits[:, [self.pad_id, self.bos_id]] = -torch.inf
                next_ids = logits.argmax(dim=-1).masked_fill(finished, self.pad_id)
                ids = torch.cat([ids, next_ids[:, None]], dim=1)
                finished = finished | next_ids.eq(self.eos_id)
                if finished.all():
                    break
            return ids[:, 1:]
        finally:
            self.train(was_training)
