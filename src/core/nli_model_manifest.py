"""Public model artifact SHA256 inventory verified in CI 47032629226.

These are public file checksums, not credentials. Quality acceptance failed.
Offline lock is limited to this isolated pilot; not production approval.
"""
from copy import deepcopy

_LOCKED = {
    "added_tokens.json": {
        "size": 23,
        "sha256": "fb697283833d25e2c711f1bc37730ecd8b20f4bd5f015db1d84aefe0adc9155a"
    },
    "config.json": {
        "size": 1066,
        "sha256": "4e4430c95100d613df80fa01276f231931e1b535557cf62fbb3cc50323e50cca"
    },
    "model.safetensors": {
        "size": 557652046,
        "sha256": "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e"
    },
    "special_tokens_map.json": {
        "size": 286,
        "sha256": "9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9"
    },
    "spm.model": {
        "size": 4305025,
        "sha256": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3"
    },
    "tokenizer.json": {
        "size": 16331396,
        "sha256": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810"
    },
    "tokenizer_config.json": {
        "size": 1256,
        "sha256": "df9fd3a4482cc4a866788244824573fab8e74dadd1609d4f0e5997f9e96921dc"
    }
}


def nli_manifest():
    return deepcopy(_LOCKED)
