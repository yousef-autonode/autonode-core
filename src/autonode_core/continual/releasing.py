"""The release step of a cycle: one rollout per candidate, even if the process dies halfway."""

from collections.abc import Callable

from autonode_core.continual.cycle import Guard, Released
from autonode_core.contracts import Release, ReleaseDecision
from autonode_core.policy.acceptance import AcceptancePolicy
from autonode_core.release.rollout import Rollout, recover
from autonode_core.store import Session


def roll_out(
    session: Session,
    acceptance: AcceptancePolicy,
    original: str,
    candidate: str,
    guard: Guard,
    prepare: Callable[[Guard], Rollout],
    wait: Callable[[], None],
    shadow: Callable[[], tuple[str, ...]] = tuple,
) -> Released:
    """original is the bundle in use before any recorded release. candidate is a bundle too.

    prepare loads the candidate beside the incumbent. wait pauses between two checks, while the
    rollout serves its share of the work. shadow first lets the candidate answer copies of live
    requests, and says why it may not go on to handle any.
    """
    # A rollout cut short by a crash is withdrawn, because what it had seen is lost.
    recover(session, acceptance, original)
    earlier = [r for r in session.all(Release) if r.model == candidate]
    if earlier:
        return Released(decision=earlier[-1].decision, reason=earlier[-1].reason)
    objection = guard()
    if objection is not None:
        return Released(decision=ReleaseDecision.RETAIN, reason=objection)
    obstacles = shadow()
    if obstacles:
        reason = f"not good enough on copies of live requests: {'; '.join(obstacles)}"
        return Released(decision=ReleaseDecision.RETAIN, reason=reason)
    rollout = prepare(guard)
    rollout.start(approved_by=None)
    while rollout.check() is ReleaseDecision.STAGE:
        wait()
    last = [r for r in session.all(Release) if r.model == candidate][-1]
    return Released(decision=last.decision, reason=last.reason)
