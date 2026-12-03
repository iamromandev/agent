"""The download size from `hf download --dry-run` and the free-space check (R9)."""

from __future__ import annotations

from core.testing.image_fakes import dry_run

SAMPLE_A = dry_run(
    [
        (".gitattributes", "1.6K"),
        ("README.md", "10.0K"),
        ("editing.jpg", "2.5M"),
        ("flux-2-klein-4b.safetensors", "7.8G"),
        ("model_index.json", "446.0"),
        ("scheduler/scheduler_config.json", "486.0"),
        ("text_encoder/config.json", "-"),
        ("text_encoder/model-00001-of-00002.safetensors", "-"),
        ("tokenizer/vocab.json", "-"),
        ("transformer/diffusion_pytorch_model.safetensors", "-"),
        ("vae/config.json", "-"),
    ]
)

SAMPLE_B = dry_run(
    [
        (".DS_Store", "6.1K"),
        ("tokenizer/added_tokens.json", "707.0"),
        ("tokenizer/chat_template.jinja", "4.2K"),
        ("tokenizer/merges.txt", "1.7M"),
        ("tokenizer/tokenizer.json", "11.4M"),
        ("transformer/0.safetensors", "2.1G"),
        ("transformer/1.safetensors", "1.3G"),
        ("transformer/model.safetensors.index.json", "61.6K"),
        ("vae/0.safetensors", "164.7M"),
        ("z_image_example.png", "1.2M"),
    ],
    "21 files (out of 21) totalling 5.9G",
)


























