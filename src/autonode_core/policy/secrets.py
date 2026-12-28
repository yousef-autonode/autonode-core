"""Finds credentials by their well-known shapes. It cannot find a password in plain words."""

import re

from pydantic import JsonValue

SECRETS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:.*?-----END [A-Z ]*PRIVATE KEY-----)?"
    r"|\bAKIA[0-9A-Z]{16}\b|\bhf_[A-Za-z0-9]{30,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_\w{30,}|\ba[ks]-[A-Za-z0-9]{20,}"
    r"|\bsk-[A-Za-z0-9_-]{20,}|\bxox[abp]-[A-Za-z0-9-]{10,}",
    re.DOTALL,
)
REMOVED = "[credential removed]"


def scrub(value: JsonValue) -> tuple[JsonValue, int]:
    """The value without credentials, and how many were taken out."""
    if isinstance(value, str):
        return SECRETS.subn(REMOVED, value)
    if isinstance(value, list):
        items = [scrub(item) for item in value]
        return [item for item, _ in items], sum(count for _, count in items)
    if isinstance(value, dict):
        fields = {name: scrub(item) for name, item in value.items()}
        cleaned: JsonValue = {name: item for name, (item, _) in fields.items()}
        return cleaned, sum(count for _, count in fields.values())
    return value, 0
