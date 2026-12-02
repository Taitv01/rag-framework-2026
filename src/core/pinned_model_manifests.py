"""SHA256 lock derived from identical verified manifests in CI 46891116573.

Both aggregate jobs verified 11 assets against pinned upstream metadata.
Quality acceptance failed. Review and rerun acceptance before updating lock.
"""
from copy import deepcopy

_LOCKED = {
    "reranker": {
        "config.json": {
            "size": 795,
            "sha256": "13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a"
        },
        "model.safetensors": {
            "size": 2271071852,
            "sha256": "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
        },
        "sentencepiece.bpe.model": {
            "size": 5069051,
            "sha256": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"
        },
        "special_tokens_map.json": {
            "size": 964,
            "sha256": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835"
        },
        "tokenizer.json": {
            "size": 17098273,
            "sha256": "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15"
        },
        "tokenizer_config.json": {
            "size": 1173,
            "sha256": "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4"
        }
    },
    "reader": {
        "config.json": {
            "size": 605,
            "sha256": "ca7df357689e66661e1ca8011eeea04d9981114e8f4989e8b89f79b78f931bda"
        },
        "model.safetensors": {
            "size": 1109846632,
            "sha256": "b3b3953828b8bc7794dc785ab29fb35d1efc988531633dd7bcf871728f883dd1"
        },
        "sentencepiece.bpe.model": {
            "size": 5069051,
            "sha256": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"
        },
        "special_tokens_map.json": {
            "size": 150,
            "sha256": "7638f5bbbe86ef6d604ef28ad3647dc690d6d117c81c0d63e885416be8da1150"
        },
        "tokenizer_config.json": {
            "size": 79,
            "sha256": "7a33226d4265e3989cc6341666af179d0cc710136f4059aae0dd8c0797cba556"
        }
    }
}


def pinned_manifest(name):
    return deepcopy(_LOCKED[name])


def all_pinned_manifests():
    return deepcopy(_LOCKED)
