import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


class LSTMModel(nn.Module):
    def __init__(self, input_shape, output_len):
        super().__init__()
        _, input_dim = input_shape

        self.lstm1 = nn.LSTM(
            input_size=input_dim,
            hidden_size=128,
            batch_first=True,
            bidirectional=True,
        )
        self.lstm2 = nn.LSTM(
            input_size=128 * 2,
            hidden_size=64,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(64 * 2, output_len)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x


class TransformerModel(nn.Module):
    def __init__(self, input_shape, output_len, num_heads=8, d_model=256, dropout=0.1):
        super().__init__()
        seq_len, input_dim = input_shape
        self.seq_len = seq_len
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Embedding(seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.fc = nn.Linear(d_model, output_len)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.input_proj(x)
        x = x + self.pos_embedding(positions)
        x = self.encoder(x)
        x = x.mean(dim=1)
        x = self.fc(x)
        return x


def _sinusoidal_position_encoding(length, dim, device):
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-np.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)


class PatchMixerTransformerModel(nn.Module):
    def __init__(
        self,
        input_shape,
        output_len,
        d_model=192,
        num_heads=6,
        dropout=0.1,
        num_layers=3,
        patch_len=16,
        patch_stride=8,
    ):
        super().__init__()
        seq_len, input_dim = input_shape
        self.seq_len = seq_len
        self.target_skip = nn.Linear(seq_len, output_len)
        patch_len = min(patch_len, seq_len)
        patch_stride = min(max(1, patch_stride), patch_len)

        self.input_proj = nn.Linear(input_dim, d_model)
        self.patch_embed = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=patch_len,
            stride=patch_stride,
            padding=patch_len // 2,
        )

        self.local_conv_small = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.local_conv_large = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.local_fuse = nn.Sequential(
            nn.Conv1d(d_model * 2, d_model, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.feature_gate = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.fc = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_len),
        )

    def forward(self, x):
        raw_target = x[:, :, 0]
        raw_feature_summary = x.mean(dim=1)
        x = self.input_proj(x)

        local_in = x.transpose(1, 2)
        local_small = self.local_conv_small(local_in)
        local_large = self.local_conv_large(local_in)
        local_tokens = self.local_fuse(torch.cat([local_small, local_large], dim=1)).transpose(1, 2)
        local_repr = local_tokens.mean(dim=1)

        patch_tokens = self.patch_embed(local_in).transpose(1, 2)
        patch_tokens = patch_tokens + _sinusoidal_position_encoding(
            patch_tokens.size(1),
            patch_tokens.size(2),
            patch_tokens.device,
        )
        patch_tokens = self.encoder(patch_tokens)

        attn_score = self.attn_pool(patch_tokens)
        attn_weight = torch.softmax(attn_score, dim=1)
        global_repr = torch.sum(patch_tokens * attn_weight, dim=1)

        feature_context = self.feature_gate(raw_feature_summary)
        fused_repr = torch.cat([global_repr, local_repr * feature_context], dim=-1)
        pred = self.fc(fused_repr)
        pred = pred + self.target_skip(raw_target)
        return pred


def build_lstm_model(input_shape, output_len):
    return LSTMModel(input_shape, output_len)


def build_transformer_model(input_shape, output_len, num_heads=8, d_model=256):
    return TransformerModel(input_shape, output_len, num_heads=num_heads, d_model=d_model)


def build_patch_mixer_transformer_model(input_shape, output_len, num_heads=6, d_model=192, num_layers=3):
    return PatchMixerTransformerModel(
        input_shape,
        output_len,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
    )


def _to_tensor(x, dtype=torch.float32):
    if torch.is_tensor(x):
        return x.to(dtype)
    return torch.tensor(np.asarray(x), dtype=dtype)


def train(model_name, X_train, Y_train, batch_size, epochs=100, lr=1e-3, device=None, verbose=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    X_train = _to_tensor(X_train, dtype=torch.float32)
    Y_train = _to_tensor(Y_train, dtype=torch.float32)
    if Y_train.ndim == 1:
        Y_train = Y_train.unsqueeze(-1)

    dataset = TensorDataset(X_train, Y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_shape = tuple(X_train.shape[1:])
    output_len = Y_train.shape[1]

    if model_name == "LSTM":
        model = build_lstm_model(input_shape, output_len)
    elif model_name == "Transformer":
        model = build_transformer_model(input_shape, output_len)
    elif model_name == "PatchMixerTransformer":
        model = build_patch_mixer_transformer_model(input_shape, output_len)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    epoch_iter = tqdm(range(epochs), desc=f"{model_name} training", dynamic_ncols=True, leave=True) if verbose else range(epochs)
    for epoch in epoch_iter:
        total_loss = 0.0
        num_batches = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        if verbose and num_batches > 0:
            epoch_iter.set_postfix(loss=f"{total_loss / num_batches:.6f}", epoch=epoch + 1)

    return model
