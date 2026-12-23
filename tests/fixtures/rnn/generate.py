"""Regenerate torch.safetensors, the PyTorch reference for tests/recurrent.rs.

    uv run --with torch --with safetensors --with numpy generate.py

Every tensor is named `<layer>.<shape>.<what>`: `param.*` is the module's
state_dict, `h0`/`c0` the initial state, `output`/`h`/`c` the results on full
sequences, and `short_*` the results with the batch cut to LENGTHS.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

INPUT, HIDDEN, BATCH, SEQ = 3, 4, 3, 5
LENGTHS = [3, 5, 1]

LAYERS = {
    "rnn_tanh": lambda **kw: nn.RNN(INPUT, HIDDEN, nonlinearity="tanh", **kw),
    "rnn_relu": lambda **kw: nn.RNN(INPUT, HIDDEN, nonlinearity="relu", **kw),
    "lstm": lambda **kw: nn.LSTM(INPUT, HIDDEN, **kw),
    "gru": lambda **kw: nn.GRU(INPUT, HIDDEN, **kw),
}
SHAPES = {
    "single": dict(num_layers=1),
    "stacked": dict(num_layers=2, bidirectional=True),
}


@torch.no_grad()
def main():
    torch.manual_seed(0)
    x = torch.randn(BATCH, SEQ, INPUT)
    tensors = {"x": x, "lengths": torch.tensor(LENGTHS)}
    for layer, build in LAYERS.items():
        for shape, options in SHAPES.items():
            module = build(batch_first=True, **options)
            case = f"{layer}.{shape}"
            for name, value in module.state_dict().items():
                tensors[f"{case}.param.{name}"] = value
            states = module.num_layers * (2 if module.bidirectional else 1)
            names = ["h", "c"] if layer == "lstm" else ["h"]
            initial = [torch.randn(states, BATCH, HIDDEN) for _ in names]
            for name, value in zip(names, initial):
                tensors[f"{case}.{name}0"] = value
            initial = tuple(initial) if layer == "lstm" else initial[0]

            packed = pack_padded_sequence(
                x, LENGTHS, batch_first=True, enforce_sorted=False
            )
            short, short_state = module(packed, initial)
            short, _ = pad_packed_sequence(short, batch_first=True, total_length=SEQ)
            for prefix, (output, state) in {
                "": module(x, initial),
                "short_": (short, short_state),
            }.items():
                tensors[f"{case}.{prefix}output"] = output
                state = state if layer == "lstm" else (state,)
                for name, value in zip(names, state):
                    tensors[f"{case}.{prefix}{name}"] = value
    # safetensors refuses views and shared storage.
    tensors = {name: value.contiguous().clone() for name, value in tensors.items()}
    save_file(tensors, Path(__file__).with_name("torch.safetensors"))


main()
