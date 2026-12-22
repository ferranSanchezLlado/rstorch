"""Regenerate the PyTorch fixtures that tests/import_weights.rs loads.

    uv run --python 3.12 --with torch --with safetensors --with numpy \
        tests/fixtures/import/generate.py

Two tiny models with random weights, each with an input and the output PyTorch
computes for it:

- cnn: a convolution, batch norm and linear layer in one F32 file.
- gpt: a one-block transformer that stores its weights the way GPT-2 does
  (transposed linear weights, fused query/key/value, a U8 mask buffer, the
  output weight tied to the embedding), in BF16 across two shards.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).parent
WIDTH, HEADS, VOCAB, CONTEXT = 8, 2, 11, 6


class Cnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4 * 3 * 3, 3)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn(self.conv(x))), 2)
        return self.fc(x.flatten(1))


class Conv1D(nn.Module):
    """GPT-2's linear layer: the weight is [in, out], not [out, in]."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(inputs, outputs) * 0.3)
        self.bias = nn.Parameter(torch.randn(outputs) * 0.1)

    def forward(self, x):
        return x @ self.weight + self.bias


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = Conv1D(WIDTH, 3 * WIDTH)
        self.c_proj = Conv1D(WIDTH, WIDTH)
        mask = torch.tril(torch.ones(CONTEXT, CONTEXT, dtype=torch.uint8))
        self.register_buffer("bias", mask.view(1, 1, CONTEXT, CONTEXT))

    def forward(self, x):
        batch, length, _ = x.shape
        q, k, v = (
            part.view(batch, length, HEADS, -1).transpose(1, 2)
            for part in self.c_attn(x).split(WIDTH, dim=2)
        )
        scores = q @ k.transpose(-2, -1) / (WIDTH // HEADS) ** 0.5
        blocked = self.bias[:, :, :length, :length] == 0
        weights = scores.masked_fill(blocked, float("-inf")).softmax(-1)
        return self.c_proj((weights @ v).transpose(1, 2).reshape(batch, length, WIDTH))


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_fc = Conv1D(WIDTH, 2 * WIDTH)
        self.c_proj = Conv1D(2 * WIDTH, WIDTH)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(WIDTH)
        self.attn = Attention()
        self.ln_2 = nn.LayerNorm(WIDTH)
        self.mlp = Mlp()

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class Gpt(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(VOCAB, WIDTH),
                "h": nn.ModuleList([Block()]),
                "ln_f": nn.LayerNorm(WIDTH),
            }
        )

    def forward(self, tokens):
        x = self.transformer["wte"](tokens)
        for block in self.transformer["h"]:
            x = block(x)
        return self.transformer["ln_f"](x) @ self.transformer["wte"].weight.T


def randomize_norms(model):
    """Move every affine norm parameter off its default of ones and zeros, so
    that an import which skips or swaps them changes the output."""
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            module.weight.copy_(1 + 0.5 * torch.randn_like(module.weight))
            module.bias.copy_(0.5 * torch.randn_like(module.bias))


def save(tensors, name):
    tensors = {key: value.detach().contiguous().clone() for key, value in tensors.items()}
    save_file(tensors, HERE / name, metadata={"format": "pt"})


@torch.no_grad()
def cnn():
    torch.manual_seed(0)
    model = Cnn()
    randomize_norms(model)
    for _ in range(3):  # move the running statistics off their defaults
        model(torch.randn(8, 2, 6, 6) * 2 + 1)
    model.eval()
    x = torch.randn(2, 2, 6, 6)
    save(model.state_dict(), "cnn.safetensors")
    save({"input": x, "output": model(x)}, "cnn_expected.safetensors")


@torch.no_grad()
def gpt():
    torch.manual_seed(1)
    model = Gpt()
    randomize_norms(model)
    # Round the weights to BF16, then compute the expected output in F32 from
    # the rounded values: that is what a BF16 file loaded into an F32 model is.
    for tensor in model.parameters():
        tensor.copy_(tensor.to(torch.bfloat16).float())
    model.eval()
    tokens = torch.randint(0, VOCAB, (2, CONTEXT))
    # The projections as separate [out, in] linear layers. The output alone
    # cannot check them all: a key bias cancels in the softmax.
    fused = model.transformer["h"][0].attn.c_attn
    projections = {}
    for index, name in enumerate(["q_proj", "k_proj", "v_proj"]):
        columns = slice(index * WIDTH, (index + 1) * WIDTH)
        projections[f"{name}.weight"] = fused.weight[:, columns].T
        projections[f"{name}.bias"] = fused.bias[columns]
    save(
        {"input": tokens, "output": model(tokens), **projections},
        "gpt_expected.safetensors",
    )

    state = {
        name: tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
        for name, tensor in model.state_dict().items()
    }
    names = list(state)
    half = len(names) // 2
    shards = {
        "gpt-00001-of-00002.safetensors": names[:half],
        "gpt-00002-of-00002.safetensors": names[half:],
    }
    for file, members in shards.items():
        save({name: state[name] for name in members}, file)
    index = {
        "metadata": {"total_size": sum(t.nbytes for t in state.values())},
        "weight_map": {name: file for file, members in shards.items() for name in members},
    }
    (HERE / "gpt.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


cnn()
gpt()
