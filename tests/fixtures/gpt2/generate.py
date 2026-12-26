"""Write the fixtures of tests/gpt2.rs with Hugging Face Transformers.

    uv venv --python 3.12 venv
    uv pip install --python venv torch transformers safetensors
    venv/bin/python tests/fixtures/gpt2/generate.py

A tiny random GPT-2 is saved in the two forms its weights are published in:
`lm_head/` is what `GPT2LMHeadModel.save_pretrained` writes, with a
`transformer.` prefix, and `base/` is like the original `openai-community/gpt2`,
without the prefix but with the causal mask of every layer. `expected.safetensors`
holds what Transformers computes from them.

With `--real [DIRECTORY]`, print the values that the ignored test compares the
published model with instead. That needs about 1.5 GB of memory, and, without a
directory that holds the files, downloads 548 MB into the Hugging Face cache.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import GPT2Config, GPT2LMHeadModel

HERE = Path(__file__).parent
CONTEXT = 32


# Fields without influence on the logits.
ACCEPTED = [
    {"is_decoder": False},
    {"is_causal": True},
    {"use_cache": False},
    {"reorder_and_upcast_attn": True, "attn_implementation": "eager"},
    {"summary_type": "mean", "summary_use_proj": False, "summary_first_dropout": 0.9},
    {"n_ctx": 16},
    {"n_inner": 64},
    {"per_layer_config": {}, "pruned_heads": {}, "quantization_config": None},
    {"layer_norm_eps": 0.5, "hidden_act": "relu", "position_embedding_type": "relative_key"},
    {"activation_function": "gelu_pytorch_tanh"},
    {
        "hidden_size": 16,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "max_position_embeddings": 32,
    },
]
# Fields with one that DecoderTransformer cannot represent.
REFUSED = [
    {"is_causal": False},
    {"scale_attn_weights": False},
    {"scale_attn_by_inverse_layer_idx": True},
    {"layer_norm_epsilon": 0.5},
    {"activation_function": "relu"},
]


def save(tensors, path):
    tensors = {name: tensor.detach().contiguous().clone() for name, tensor in tensors.items()}
    save_file(tensors, path, metadata={"format": "pt"})


def tiny():
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=64, n_positions=CONTEXT, n_embd=16, n_layer=2, n_head=2)
    model = GPT2LMHeadModel(config).eval()
    with torch.no_grad():
        # The default initialization is so small that every layer is nearly the
        # identity, and it leaves the biases at zero.
        for tensor in model.parameters():
            tensor.add_(0.3 * torch.randn_like(tensor))

    model.save_pretrained(HERE / "lm_head")
    (HERE / "lm_head/generation_config.json").unlink(missing_ok=True)

    (HERE / "base").mkdir(exist_ok=True)
    (HERE / "base/config.json").write_bytes((HERE / "lm_head/config.json").read_bytes())
    mask = torch.tril(torch.ones(CONTEXT, CONTEXT)).view(1, 1, CONTEXT, CONTEXT)
    masks = {f"h.{layer}.attn.bias": mask for layer in range(config.n_layer)}
    save({**model.transformer.state_dict(), **masks}, HERE / "base/model.safetensors")

    tokens = torch.randint(0, config.vocab_size, (2, 12))
    logits = model(tokens).logits
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
    loss.backward()

    greedy = tokens
    for _ in range(CONTEXT - tokens.shape[1]):
        last = model(greedy).logits[:, -1]
        best = last.topk(2).values
        assert (best[:, 0] - best[:, 1]).min() > 1e-3, "a tie that rounding could flip"
        greedy = torch.cat([greedy, last.argmax(-1, keepdim=True)], 1)
    # What Transformers computes from the same weights if the config says
    # something else, which `variants` in tests/gpt2.rs repeats.
    def variant(**fields):
        changed = GPT2Config(**{**config.to_dict(), **fields})
        other = GPT2LMHeadModel.from_pretrained(HERE / "lm_head", config=changed).eval()
        with torch.no_grad():
            return other(tokens[:1]).logits

    first = logits[:1]
    for fields in ACCEPTED:
        assert (variant(**fields) - first).abs().max() < 1e-5, fields
    for fields in REFUSED:
        assert (variant(**fields) - first).abs().max() > 1e-2, fields

    save(
        {
            "four_heads": variant(num_attention_heads=4),
            "exact_gelu": variant(activation_function="gelu"),
            "tokens": tokens,
            "logits": logits,
            "greedy": greedy,
            "token_embedding_grad": model.transformer.wte.weight.grad,
        },
        HERE / "expected.safetensors",
    )


@torch.no_grad()
def real():
    from transformers import GPT2TokenizerFast

    name = sys.argv[2] if len(sys.argv) > 2 else "openai-community/gpt2"
    tokenizer = GPT2TokenizerFast.from_pretrained(name, token=False)
    model = GPT2LMHeadModel.from_pretrained(name, token=False, dtype=torch.float32).eval()
    prompt = "The capital of France is"
    tokens = tokenizer(prompt, return_tensors="pt").input_ids
    logits = model(tokens).logits[0]
    print("prompt", json.dumps(prompt), tokens[0].tolist())
    for position in (0, -1):
        print("logits", position, [round(x, 4) for x in logits[position, :8].tolist()])
    print("sum of the last logits", logits[-1].double().sum().item())
    out = model.generate(tokens, max_new_tokens=20, do_sample=False, pad_token_id=50256)
    new = out[0, tokens.shape[1] :]
    print("greedy", new.tolist(), json.dumps(tokenizer.decode(new)))


real() if "--real" in sys.argv else tiny()
