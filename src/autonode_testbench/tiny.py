"""A very small model with random weights, for trying the whole path without a GPU or a download."""

import json
from collections.abc import Iterable
from pathlib import Path

from autonode_core.models import ModelManifest, file_digest

# The same layout as the Qwen models' own template, without images and other extras.
TEMPLATE = """\
{%- for message in messages %}
{%- if message.role == 'system' %}<|im_start|>system
{% if tools %}# Tools
{% for tool in tools %}{{ tool | tojson }}
{% endfor %}{% endif %}{{ message.content }}<|im_end|>
{% elif message.role == 'tool' %}<|im_start|>user
<tool_response>
{{ message.content }}
</tool_response><|im_end|>
{% elif message.role == 'assistant' %}<|im_start|>assistant
{{ message.content }}{% for call in message.tool_calls or [] %}<tool_call>
<function={{ call.function.name }}>
{% for name, value in call.function.arguments.items() %}<parameter={{ name }}>
{{ value if value is string else value | tojson }}
</parameter>
{% endfor %}</function>
</tool_call>{% endfor %}<|im_end|>
{% else %}<|im_start|>user
{{ message.content }}<|im_end|>
{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""
SPECIAL = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]


def make_tiny_model(folder: Path, texts: Iterable[str], seed: int = 0) -> ModelManifest:
    """texts teach the tokenizer its words."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoConfig, AutoModelForImageTextToText, PreTrainedTokenizerFast

    words = Tokenizer(models.BPE())
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=1000,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    words.train_from_iterator(texts, trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words, eos_token=SPECIAL[0], pad_token=SPECIAL[2]
    )
    tokenizer.chat_template = TEMPLATE
    size = len(tokenizer)
    config = AutoConfig.for_model(
        "qwen3_5",
        text_config={
            "vocab_size": size,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "full_attention"] * 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "max_position_embeddings": 4096,
            "eos_token_id": 0,
            "pad_token_id": 2,
            "tie_word_embeddings": True,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 2,
            "out_hidden_size": 128,
            "intermediate_size": 32,
        },
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    folder.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_config(config).float()
    # Words this small could never be told apart with confidence, and training leaves them alone.
    model.get_input_embeddings().weight.data *= 10
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    kept = {path.name: file_digest(path) for path in sorted(folder.iterdir()) if path.is_file()}
    architecture = json.loads((folder / "config.json").read_text())["architectures"][0]
    return ModelManifest(
        source="autonode/tiny",
        revision="0" * 40,
        license="none",
        architecture=architecture,
        precision="float32",
        context_limit=4096,
        stop_token_ids=(0, 2),
        files=kept,
    )
