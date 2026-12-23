"""Golden data for the byte-level BPE tests, produced by Hugging Face `tokenizers`.

    pip install tokenizers==0.23.3
    python generate.py              # rewrites tokenizer.json and golden.json here
    python generate.py DIR [COUNT]  # writes DIR/golden.json for DIR/tokenizer.json

The second form checks a real tokenizer on COUNT (default 20000) random strings:
put GPT-2's vocab.json, merges.txt and tokenizer.json in DIR, run it, then

    RSTORCH_GPT2_DIR=DIR cargo test --test byte_level_bpe -- --ignored
"""

import json
import random
import sys
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

CORPUS = """
The quick brown fox doesn't jump over the lazy dog; it's the dog that'll jump.
They've said we're late, I'm sure you'd agree. "Don't," she said, "it isn't so."
In 2024 there were 365 or 366 days, 12 months and 1000 reasons: 3.14159, 42%.
for i in range(10):
    if i % 2 == 0:
        print(i, "is even")
Le café était fermé, où sont les élèves? Der Fluß fließt über die Brücke.
Привет, мир! Это простой текст. Γειά σου Κόσμε. 日本語のテキストです。中文文本。
مرحبا بالعالم 😀 👍 👩‍👩‍👧 the end, then the other thing and the rest of them.
""" * 4

# One entry per way of getting the split pattern or special tokens wrong.
CASES = [
    "",
    " ",
    "hello world",
    "Hello, World! it's we're I've I'm you'll he'd don't DON'T IT'S",
    "'s't 'store 'tis '' ' 's  's '\u2019s rock'n'roll 'llama 'really",
    "  leading", "trailing  ", " \n ", "a  b   c    d", "a\nb\n\nc\n\n\nd", "\t\ttabs\t \tx",
    "crlf\r\nline\r\n\r\n", "vt\x0bff\x0cnel\x85x", "\x00\x01\x1b\x1c\x1f\x7f", "a\x1cb \x1f c",
    "nbsp\u00a0x \u00a0 y", "\u2003em\u2003\u2003space", "\u3000全角\u3000 空白",
    "zero\u200bwidth\u200d\ufeffbom", "\u2028line\u2029para", "\u180emvs", "\u00adsoft",
    "😀👍 🙂", "👩‍👩‍👧 👨🏽‍💻 🏳️‍🌈 🇸🇪", "❤️ ☎️ 1️⃣",
    "日本語のテキスト 中文 한국어", "ไทย ภาษา", "हिन्दी में", "עִבְרִית", "العَرَبِيَّة ١٢٣",
    "e\u0301 cafe\u0301 n\u0303", "\u0345\u0363 marks", "Z\u0351\u036ba\u0321lgo",
    "123 4567 8 9a b0", "१२३ ٣٤ ๑๒", "Ⅻ ⅷ x² y³ ½ ¾ ① ㊿ 〇 ㉈", "𝟘𝟙 𐄇 ৴", "ªº ʰ ǅ ᾈ",
    "a_b __init__ -> != === ...", "$100 €5 £3 #tag @me", "\u0378\ue000\U000e0001\U0010ffff",
    "\u1c89 \U00010d40 \U0001ccf0", "\ua7ce \U000323b0",
    "<|endoftext|>", "a<|endoftext|>b", " <|endoftext|> ", "<|endoftext|><|endoftext|>",
    "<|endoftext|", "<<|endoftext|>>", "end  <|endoftext|>  start\n<|endoftext|>\n's",
    "<|a|> <|a|>b <|a|>> <|a|>>> <|a|b|> <|a|b|>b <|a", "<é|世> x<é|世>x",
    "a" * 40, " " * 40, "\n" * 21 + "x", "=" * 33, "ab" * 25,
]

ALPHABET = (
    list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    + list("'''''      \n\n\t\r.,!?-_()<|>\"")
    + ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", " the", " and", "ing", "  ", "<|endoftext|>"]
    + [chr(c) for c in (0x85, 0xA0, 0x1680, 0x2003, 0x2028, 0x202F, 0x3000, 0x200B, 0x200D, 0xFE0F)]
    + list("éßñĳǅʰªº²³¹½¾ⅫⅷⅩ①㊿〇१२३٣๑日本語中文한국ไทภาهمرحباПрив\u0301\u0345\u0363\u093f\u0e31")
    + ["😀", "👩‍👩‍👧", "🏽", "🇸🇪", "❤️", "1️⃣"]
)


def random_text(rng):
    pieces = []
    for _ in range(rng.randrange(1, 40)):
        if rng.random() < 0.08:
            code = rng.randrange(0x110000 if rng.random() < 0.5 else 0x3000)
            pieces.append(chr(code) if not 0xD800 <= code < 0xE000 else " ")
        else:
            pieces.append(rng.choice(ALPHABET) * rng.choice((1, 1, 1, 1, 2, 3)))
    return "".join(pieces)


def write_golden(tokenizer, texts, path):
    golden = [[text, tokenizer.encode(text).ids] for text in texts]
    lines = ",\n".join(json.dumps(entry, separators=(",", ":")) for entry in golden)
    path.write_text(f"[\n{lines}\n]\n")


def main():
    rng = random.Random(0)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        count = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
        texts = CASES + [random_text(rng) for _ in range(count)]
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        write_golden(tokenizer, texts, folder / "golden.json")
        return

    folder = Path(__file__).parent
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>"],
        show_progress=False,
    )
    tokenizer.train_from_iterator(CORPUS.splitlines(keepends=True), trainer)
    # Overlapping tokens, the longer one first; then ordinary ones: one matched
    # in the same pass, one in a later pass, and one the vocabulary already has.
    tokenizer.add_special_tokens(["<|a|>>", "<|a|>", "<é|世>"])
    tokenizer.add_tokens([AddedToken("|>b", normalized=False), AddedToken("<|a|b|>", normalized=True)])
    assert tokenizer.token_to_id("he") is not None
    tokenizer.add_tokens([AddedToken("he", normalized=True)])
    tokenizer.save(str(folder / "tokenizer.json"))
    write_golden(tokenizer, CASES + [random_text(rng) for _ in range(150)], folder / "golden.json")


if __name__ == "__main__":
    main()
