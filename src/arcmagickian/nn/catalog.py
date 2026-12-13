"""Pinned identity of the open model this package knows how to run.

The download command (a later change) fetches these files and checks the
SHA-256 values. Tests never download them. The licence is Apache-2.0.
"""

from __future__ import annotations

MINILM_L6 = {
    "id": "minilm-l6-v2",
    "repo": "sentence-transformers/all-MiniLM-L6-v2",
    "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "license": "apache-2.0",
    "hidden_size": 384,
    "num_layers": 6,
    "num_heads": 12,
    "intermediate_size": 1536,
    "vocab_size": 30522,
    "max_position_embeddings": 512,
    # File parameter count, including the unused Bert pooler (147,840).
    # The encoder this package runs is 22,565,376 parameters.
    "parameters": 22713216,
    "files": {
        "model.safetensors": {
            "sha256": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
            "size": 90868376,
        },
        "vocab.txt": {
            "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            "size": 231508,
        },
        "config.json": {
            "sha256": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
            "size": 612,
        },
    },
}
