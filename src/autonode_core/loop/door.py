"""A web address that answers like a model server, with whichever model is in use.

Put a capture.Gateway in front of it to record what it says, with forward_task, so that a request
stays with one model. Like the gateway it has no login of its own, so run it on a trusted network.
"""

import uuid
from typing import Any

from autonode_core.capture.observer import TASK
from autonode_core.loop.router import Router
from autonode_core.models import Decoding, Generation
from autonode_core.models.chat_http import ChatHTTP
from autonode_core.models.engine import Message


class Door(ChatHTTP):
    def __init__(self, address: tuple[str, int], router: Router, decoding: Decoding) -> None:
        """decoding is the one that was tested. What callers ask for instead is ignored."""
        self.router, self.decoding = router, decoding
        super().__init__(address)

    def answer(
        self, messages: list[Message], tools: list[dict[str, Any]], headers: Any
    ) -> Generation:
        # Without a task nobody can say later how the request went, but it still gets an answer.
        unit = headers.get(TASK) or f"unlinked-{uuid.uuid4().hex}"
        return self.router.engine_for(unit).generate(messages, tools, self.decoding)
