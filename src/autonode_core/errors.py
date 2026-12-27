"""Errors that carry a stable code, so callers and tests never match on message text."""


class AutoNodeError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class ContractError(AutoNodeError):
    """A record or definition does not meet its contract."""


class PolicyViolation(AutoNodeError):
    """The action is not permitted. Do not retry it unchanged."""


class ConflictError(AutoNodeError):
    """The write contradicts something already recorded."""
