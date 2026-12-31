"""Does a candidate still do what earlier models could?"""

from collections.abc import Callable, Mapping, Sequence

from autonode_core.errors import ContractError
from autonode_core.evaluation.compare import compare
from autonode_core.evaluation.grading import CaseScore


def retained(
    skills: Mapping[str, tuple[Sequence[CaseScore], Sequence[CaseScore]]],
    maximum_loss: float,
    confidence: float,
    family_of: Callable[[CaseScore], str] = lambda score: score.family,
) -> dict[str, bool]:
    """For each older skill, the reference model's scores and the candidate's on the same cases.

    A skill is kept if even the low end of the interval loses no more than maximum_loss, and no
    serious error is new. The reference should stay the same from round to round: compared only with
    the model before it, a skill could fade a little every time.
    """
    if not 0 <= maximum_loss < 1:
        raise ContractError("invalid_limit", "maximum_loss is a share of the cases")
    kept = {}
    for name, (reference, candidate) in skills.items():
        found = compare(reference, candidate, confidence, family_of=family_of)
        kept[name] = found.interval[0] >= -maximum_loss and not found.new_errors
    return kept
