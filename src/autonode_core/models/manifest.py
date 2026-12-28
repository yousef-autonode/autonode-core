"""Pinning exactly which model ran, so a result can be repeated and an adapter cannot be misused."""

import hashlib
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, StringConstraints

from autonode_core.contracts.base import Contract, Digest, Identifier
from autonode_core.errors import ContractError

Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]


class ModelManifest(Contract):
    """A base model. Branch names are not accepted as revisions, because they move."""

    source: Identifier
    revision: Commit
    license: str = Field(min_length=1)
    architecture: Identifier
    precision: Identifier
    context_limit: int = Field(ge=1)
    stop_token_ids: tuple[int, ...] = Field(min_length=1)
    # Every file the model loads from, including the tokenizer and chat template.
    files: dict[str, Digest] = Field(min_length=1)
    # The model this one was trained from. Its source and revision are the original's.
    derived_from: Digest | None = None

    @property
    def reads_images(self) -> bool:
        """Such a model has an image encoder beside its text layers. It is never used or changed."""
        return self.architecture.endswith("ForConditionalGeneration")

    def verify_files(self, folder: Path) -> None:
        _verify(self.files, folder)


def load_weights(manifest: ModelManifest, folder: Path) -> Any:
    """The model for training, or for answering inside this process."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    kind = AutoModelForImageTextToText if manifest.reads_images else AutoModelForCausalLM
    return kind.from_pretrained(folder, dtype=manifest.precision)


def fetch(manifest: ModelManifest, root: Path) -> Path:
    """Download the model if needed and check every file."""
    from huggingface_hub import snapshot_download

    folder = root / manifest.source / manifest.revision
    snapshot_download(
        manifest.source,
        revision=manifest.revision,
        local_dir=folder,
        allow_patterns=list(manifest.files),
    )
    manifest.verify_files(folder)
    return folder


class AdapterManifest(Contract):
    """Small trained weights that only make sense on the base they were trained from."""

    adapter_id: Identifier
    scope_id: Identifier
    base_digest: Digest
    files: dict[str, Digest] = Field(min_length=1)

    def verify_files(self, folder: Path) -> None:
        _verify(self.files, folder)


def _verify(files: dict[str, str], folder: Path) -> None:
    for name, expected in files.items():
        path = folder / name
        if not path.is_file():
            raise ContractError("missing_model_file", name)
        if file_digest(path) != expected:
            raise ContractError("model_file_mismatch", name)


def require_compatible(base: ModelManifest, adapter: AdapterManifest) -> None:
    if adapter.base_digest != base.digest():
        raise ContractError(
            "incompatible_adapter", f"{adapter.adapter_id} was trained on another base model"
        )


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
