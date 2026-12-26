"""Regenerate torch.safetensors, the PyTorch reference for tests/losses.rs.

    uv run --with torch --with safetensors --with numpy generate.py

Everything is F64. `x`, `y`, `soft` and so on are the operands. For each case
there is `<case>.loss`, and `<case>.grad` and `<case>.target_grad`: the
gradients of the sum of the loss, weighted by COTANGENT where there is one loss
per row or element. `<case>` is `<loss>.<options>.<reduction>`.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.set_default_dtype(torch.float64)
IGNORED = -100
torch.manual_seed(0)

# ---- operands: 6 rows of 4 classes, with logits that are right and wrong by
# little and by much.
x = torch.randn(6, 4) * torch.tensor([0.1, 1.0, 1.0, 3.0, 10.0, 40.0])[:, None]
soft = torch.randn(6, 4).softmax(1)
y = torch.randn(6, 4)
binary = torch.tensor([0.0, 1.0, 0.3, 1.0] * 6).reshape(6, 4)
labels = torch.tensor([2, 0, 3, 1, 1, 0])
padded = torch.tensor([2, IGNORED, 3, 1, IGNORED, 0])
weights = torch.tensor([0.5, 2.0, 0.0, 1.25])
pos_weight = torch.tensor([3.0, 0.5, 1.0, 10.0])
cotangent = (1.3 * torch.arange(24) + 0.2).cos() + 0.4

out = dict(x=x, soft=soft, y=y, binary=binary, labels=labels, padded=padded,
           weights=weights, pos_weight=pos_weight, cotangent=cotangent)


def record(case, loss, inputs, target):
    inputs = inputs.clone().requires_grad_()
    if target.is_floating_point():
        target = target.clone().requires_grad_()
    for reduction in ["none", "mean", "sum"]:
        value = loss(inputs, target, reduction)
        g = cotangent[: value.numel()].reshape(value.shape) if value.dim() else None
        wrt = [inputs, target] if target.is_floating_point() else [inputs]
        grads = torch.autograd.grad(value, wrt, g)
        out[f"{case}.{reduction}.loss"] = value.detach()
        for name, grad in zip(["grad", "target_grad"], grads):
            out[f"{case}.{reduction}.{name}"] = grad


for target_name, target in dict(labels=labels, padded=padded, soft=soft).items():
    for weight_name, weight in dict(plain=None, weighted=weights).items():
        for smoothing in [0.0, 0.1]:
            case = f"{target_name}_{weight_name}_{smoothing}"
            record(
                f"cross_entropy.{case}",
                lambda x, t, reduction: F.cross_entropy(
                    x, t, weight=weight, ignore_index=IGNORED,
                    label_smoothing=smoothing, reduction=reduction),
                x, target)
        if target is not soft:
            record(
                f"nll_loss.{target_name}_{weight_name}_0.0",
                lambda x, t, reduction: F.nll_loss(
                    x, t, weight=weight, ignore_index=IGNORED, reduction=reduction),
                x.log_softmax(1), target)

for name, weight in dict(plain=None, weighted=pos_weight).items():
    record(
        f"bce.{name}",
        lambda x, t, reduction: F.binary_cross_entropy_with_logits(
            x, t, pos_weight=weight, reduction=reduction),
        x, binary)
record("l1.plain", lambda x, t, reduction: F.l1_loss(x, t, reduction=reduction), x, y)
for delta in [0.5, 2.0]:
    record(
        f"huber.{delta}",
        lambda x, t, reduction: F.huber_loss(x, t, delta=delta, reduction=reduction),
        x, y)
    record(
        f"smooth_l1.{delta}",
        lambda x, t, reduction: F.smooth_l1_loss(x, t, beta=delta, reduction=reduction),
        x, y)
record("kl_div.plain", lambda x, t, reduction: F.kl_div(x, t, reduction=reduction),
       x.log_softmax(1), soft)

save_file({name: t.contiguous().clone() for name, t in out.items()},
          Path(__file__).parent / "torch.safetensors")
