"""Everything that must stay together for a released model to behave as it did when tested."""

from pathlib import Path

from pydantic import Field

from autonode_core.contracts.base import Contract, Digest, Identifier, digest_of
from autonode_core.errors import ContractError
from autonode_core.models.engine import Decoding
from autonode_core.models.manifest import AdapterManifest, ModelManifest, require_compatible
from autonode_core.workflows import TaskSpec


class Bundle(Contract):
    """Named by its digest, so any change makes another bundle."""

    scope_id: Identifier
    # Includes the tokenizer and the chat template.
    model: ModelManifest
    adapter: AdapterManifest | None = None
    # The instructions and tools the model was tested with.
    task_spec_digest: Digest
    decoding: Decoding
    # Package versions and server settings, such as {"vllm": "0.35.0"}.
    environment: dict[str, str] = Field(min_length=1)
    # None only for a model that was in use before releases were recorded.
    evaluation_id: Identifier | None = None

    def configuration(self) -> str:
        """The same for two bundles that behave the same, whatever test they name."""
        return digest_of(self.model_dump(mode="json", exclude={"evaluation_id"}))


def verify_bundle(
    bundle: Bundle,
    spec: TaskSpec,
    environment: dict[str, str],
    model_folder: Path,
    adapter_folder: Path | None = None,
) -> None:
    """Refuse to serve anything other than exactly what was tested."""
    if spec.scope_id != bundle.scope_id:
        raise ContractError("wrong_scope", f"the bundle belongs to {bundle.scope_id}")
    if spec.digest() != bundle.task_spec_digest:
        raise ContractError("task_changed", "the bundle was tested with another task definition")
    for name, tested in bundle.environment.items():
        if environment.get(name) != tested:
            raise ContractError(
                "environment_changed", f"{name} is {environment.get(name)}, tested with {tested}"
            )
    bundle.model.verify_files(model_folder)
    if bundle.adapter is None:
        return
    if bundle.adapter.scope_id != bundle.scope_id:
        raise ContractError("wrong_scope", "the adapter belongs to another scope")
    require_compatible(bundle.model, bundle.adapter)
    if adapter_folder is None:
        raise ContractError("missing_model_file", "the adapter folder")
    bundle.adapter.verify_files(adapter_folder)
