import torch
import torch.nn as nn
import torch.nn.functional as F
import config as Config


# --- FiLM---
# adapted from https://github.com/ethanjperez/film
class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation: Conditions features on Sector ID.
    """

    def __init__(self, num_features, num_sectors, embedding_dim=16):
        super().__init__()
        self.sector_emb = nn.Embedding(num_sectors, embedding_dim)
        self.projector = nn.Linear(embedding_dim, num_features * 2)

    def forward(self, x, sector_ids):
        # x: (B, C, T) | sector_ids: (B,)
        emb = self.sector_emb(sector_ids)
        params = self.projector(emb)
        gamma, beta = params.chunk(2, dim=1)
        return x * (1 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)

# --- TCN---
# adapated from  https://github.com/locuslab/TCN
class TemporalBlock(nn.Module):
    """
    A Residual Block with Dilated Causal Convolutions. Dilation lowers layers
    needed and Causal stores the enriched representation in the last element. Note that
    since we feed a sequence of t timesteps to predict t+1, there is no info leakage

    Args:
        n_inputs (int): Number of input channels.
        n_outputs (int): Number of output channels.
        kernel_size (int): Size of the kernel.
        stride (int): Stride of the convolution.
        dilation (int): The spacing between kernel points
        padding (int): The number of zeros to pad on the LEFT side of the input.
                       calculated as: (kernel_size - 1) * dilation
        dropout (float, optional): Probability of an element to be zeroed. Default: 0.2.

    Shape:
        - Input: (Batch, n_inputs, Time)
        - Output: (Batch, n_outputs, Time)
        - Note: Output time dimension is identical to Input time dimension.
    """

    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()

        self.padding = padding
        self.dropout_rate = dropout

        # Layer 1
        self.conv1 = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=0, dilation=dilation)
        )
        self.relu1 = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)

        # Layer 2
        self.conv2 = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=0, dilation=dilation)
        )
        self.relu2 = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)

        # align inputs with output dims to allow residuals to be added
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.GELU()

    def forward(self, x):
        # Block 1
        # F.pad arguments for 1D input (B, C, T) are (pad_left, pad_right)
        out = F.pad(x, (self.padding, 0))
        out = self.conv1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        # Block 2
        out = F.pad(out, (self.padding, 0))
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        # Residual
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCN_FeatureExtractor(nn.Module):

    """
        A stack of TemporalBlocks that extracts hierarchical features from time-series data.
        Accepts raw input (batch x input features x time steps) & stack configuration [h-dim,h_dim..]
        and applies 2**x progressive dilation so that the entire time sequence is covered at the end.
        Also, applies FiLM upfront so we weight features differently by sector.

        Args:
            num_inputs (int): # input features per time step (e.g., 14 technical indicators).
            dims_per_layer (list[int]): A list with # output channels for each layer.
                                      - len(list) = # Config.TCN_LEVELS i.e., # stacked layers.
                                      - values in list = Config.D_MODEL i.e., hidden dimension.
            kernel_size (int, optional): Size of the 1D convolution kernel. Default: 2.
            dropout (float, optional): Probability of dropout regularization. Default: 0.2.

        Shape:
            - Input:  (Batch, num_inputs, Time)
            - Sector IDs (optional): (Batch,) - required if use_film is True.
            - Output: (Batch, dims_per_layer[-1], Time)
        """

    def __init__(self, num_inputs, dims_per_layer, kernel_size=2, dropout=0.2):
        super().__init__()
        self.film = FiLMLayer(num_inputs, Config.NUM_SECTORS)

        # container for the layers
        layers = []

        # iterate through the layer configuration list
        for i in range(len(dims_per_layer)):

            # calculate dilation for the layer
            dilation_size = 2 ** i

            # we go num_inputs -> hidden_dim -> hidden_dim...
            in_channels = num_inputs if i == 0 else dims_per_layer[i - 1]
            out_channels = dims_per_layer[i]

            # we calculate padding
            pad_size = (kernel_size - 1) * dilation_size

            # create the temporal block
            layers += [TemporalBlock(
                in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                padding=pad_size, dropout=dropout
            )]

        # and stack up the layers sequentially to build the network
        self.network = nn.Sequential(*layers)

    def forward(self, x, sector_ids=None):
        # apply FiLM
        x = self.film(x, sector_ids)
        # process through network
        return self.network(x)

# --- ROTARY EMBEDDING---
# adapted from https://github.com/ZhuiyiTechnology/roformer

class RotaryEmbedding(nn.Module):
    """
    RoPE: Encodes relative positions by rotating query/key vectors.
    """
    def __init__(self, dim, max_seq_len=512):
        super().__init__()
        # calculate rotation frequencies
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        # create grid of time steps
        t = torch.arange(max_seq_len).type_as(inv_freq)
        # calculate rotation angles
        freqs = torch.einsum('i,j->ij', t, inv_freq)
        # format to apply cos & sin
        emb = torch.cat((freqs, freqs), dim=-1)
        # save once
        self.register_buffer('freqs', emb)

    def forward(self, x, seq_len=None):
       # retireve sine & cos for current sequence
        return self.freqs[:seq_len, :].cos(), self.freqs[:seq_len, :].sin()

    @staticmethod
    def apply(x, cos, sin):
        """Rotates vector x using precomputed cos/sin tables."""
        # split the vector
        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        # apply rotation
        return (x * cos) + (torch.cat((-x2, x1), dim=-1) * sin)

# --- TRANSFORMER---
class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.self_attn = nn.Linear(d_model, 3 * d_model)
        self.nhead = nhead

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, rope_cos, rope_sin):
        B, T, C = x.size()
        residual = x

        x_norm = self.norm1(x)

        # Attention
        q, k, v = self.self_attn(x_norm).chunk(3, dim=-1)
        head_dim = C // self.nhead

        q = q.view(B, T, self.nhead, head_dim).transpose(1, 2)
        k = k.view(B, T, self.nhead, head_dim).transpose(1, 2)
        v = v.view(B, T, self.nhead, head_dim).transpose(1, 2)

        cos, sin = rope_cos.view(1, 1, T, head_dim), rope_sin.view(1, 1, T, head_dim)

        # Call the static method
        q, k = RotaryEmbedding.apply(q, cos, sin), RotaryEmbedding.apply(k, cos, sin)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        x = residual + self.dropout1(out)

        # residual, norm and linear
        residual = x
        x = self.norm2(x)
        x = self.linear2(self.dropout(F.gelu(self.linear1(x))))
        x = residual + self.dropout2(x)

        return x

# --- MAIN MODEL---

class AlphaStrategist(nn.Module):

    def __init__(self):
        super().__init__()
        self.tcn = TCN_FeatureExtractor(
            Config.INPUT_CHANNELS, [Config.D_MODEL] * Config.TCN_LEVELS, Config.TCN_KERNEL, Config.DROPOUT
        )
        self.rope = RotaryEmbedding(Config.D_MODEL // Config.N_HEADS, Config.LOOKBACK_WINDOW)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(Config.D_MODEL, Config.N_HEADS, dropout=Config.DROPOUT)
            for _ in range(Config.TRANSFORMER_LAYERS)
        ])
        self.head = nn.Linear(Config.D_MODEL, Config.NUM_CLASSES)

    def forward(self, x, sector_ids):
        # x: (B, C, T) -> TCN -> (B, C, T)
        x = self.tcn(x, sector_ids)
        x = x.transpose(1, 2)  # (B, T, C) for Transformer

        cos, sin = self.rope(x, x.shape[1])

        for layer in self.layers:
            x = layer(x, cos, sin)

        return self.head(x[:, -1, :])