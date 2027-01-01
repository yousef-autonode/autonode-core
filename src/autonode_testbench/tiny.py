"""Very small models with random weights, for trying the whole path without a GPU or a download.

There are two. They share no architecture, layer names, template, special words, way of writing tool
calls or end token, so whatever works with both does not rest on how one of them does things.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from autonode_core.models import ModelManifest
from autonode_core.models.template import describe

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

# The layout of the Llama models, with the tool calls of the Hermes ones.
OTHER_TEMPLATE = """\
<|begin|>{%- for message in messages %}
{%- if message.role == 'assistant' %}<|head|>assistant<|/head|>

{{ message.content }}{% for call in message.tool_calls or [] %}<tool_call>
{{ {'name': call.function.name, 'arguments': call.function.arguments} | tojson }}
</tool_call>{% endfor %}<|eot|>
{%- else %}<|head|>{{ 'ipython' if message.role == 'tool' else message.role }}<|/head|>

{{ message.content }}
{%- if loop.first and tools %}{% for tool in tools %}

{{ tool | tojson }}{% endfor %}{% endif %}<|eot|>
{%- endif %}{% endfor %}{% if add_generation_prompt %}<|head|>assistant<|/head|>

{% endif %}"""
# The first one ends a whole text. Only the second ends a turn.
OTHER_SPECIAL = ["<|end_of_text|>", "<|eot|>", "<|begin|>", "<|head|>", "<|/head|>"]


def _tokenizer(texts: Iterable[str], special: list[str], vocabulary: int, template: str) -> Any:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    words = Tokenizer(models.BPE())
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocabulary,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    words.train_from_iterator(texts, trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=words, eos_token=special[0])
    tokenizer.chat_template = template
    return tokenizer


def _save(model: Any, tokenizer: Any, folder: Path, source: str) -> ModelManifest:
    # Words this small could never be told apart with confidence, and training leaves them alone.
    model.get_input_embeddings().weight.data *= 10
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return describe(folder, source, "0" * 40, "none")


def make_tiny_model(folder: Path, texts: Iterable[str], seed: int = 0) -> ModelManifest:
    """texts teach the tokenizer its words."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    tokenizer = _tokenizer(texts, SPECIAL, 1000, TEMPLATE)
    tokenizer.pad_token = SPECIAL[2]
    config = AutoConfig.for_model(
        "qwen3_5",
        text_config={
            "vocab_size": len(tokenizer),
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
            "eos_token_id": [0, 2],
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
    model = AutoModelForImageTextToText.from_config(config).float()
    return _save(model, tokenizer, folder, "autonode/tiny")


def make_other_model(folder: Path, texts: Iterable[str], seed: int = 0) -> ModelManifest:
    """The second one. Its layers that come in pairs elsewhere are a single one here."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    tokenizer = _tokenizer(texts, OTHER_SPECIAL, 800, OTHER_TEMPLATE)
    config = AutoConfig.for_model(
        "phi3",
        vocab_size=len(tokenizer),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=2048,
        original_max_position_embeddings=2048,
        bos_token_id=2,
        eos_token_id=[0, 1],
        pad_token_id=0,
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(config).float()
    return _save(model, tokenizer, folder, "autonode/other_tiny")
