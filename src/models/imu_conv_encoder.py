"""Convolutional transformer for IMU word recognition with CTC."""

import torch


class IMUConvEncoder(torch.nn.Module):
    def __init__(self, vocab_size, input_channels=6, hidden_dim=64):
        super().__init__()

        self.cnn = torch.nn.Conv1d(input_channels, hidden_dim, kernel_size=5, padding=2)
        self.positions = torch.nn.Embedding(2048, hidden_dim)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(layer, num_layers=2)
        self.output = torch.nn.Linear(hidden_dim, vocab_size)

    def forward(self, accelerometer, gyroscope, lengths):
        # Combine sensor channels: [batch, time, channels].
        x = torch.cat([accelerometer, gyroscope], dim=-1)
        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        x = torch.relu(x)

        positions = torch.arange(x.shape[1], device=x.device)
        padding_mask = positions.unsqueeze(0) >= lengths.to(x.device).unsqueeze(1)
        x = x + self.positions(positions)
        x = self.encoder(x, src_key_padding_mask=padding_mask)

        # CTC expects [time, batch, vocabulary] log probabilities.
        return self.output(x).log_softmax(dim=-1).transpose(0, 1)

