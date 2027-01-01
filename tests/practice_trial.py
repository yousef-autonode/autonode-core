"""Does choosing tasks by difficulty help? The same tiny model, the same attempts, other cases to
measure on. Run it by itself for several seeds: python tests/practice_trial.py 5"""

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import memos

from autonode_core.contracts import Method
from autonode_core.environments import Case, Receipt
from autonode_core.evaluation import CaseScore
from autonode_core.models import ModelManifest, opening_messages
from autonode_core.training import (
    JOBS,
    Codec,
    Demonstration,
    Lesson,
    ReinforcementJob,
    TaskChoice,
    collect,
    renderer,
    teach,
)

# The model starts out sure about the first ones and torn about the last.
SURE = ("rent", "fuel", "paper", "travel", "phones", "chairs", "water", "bread")
TORN = ("boats", "music")
WRONG = "I do not know."


RIGHT = "Approve it."


def cases(subjects: tuple[str, ...], numbers: range) -> list[Case]:
    return [
        Case(
            case_id=f"{subject}-{number}",
            family=f"{subject}-{number}",
            inputs={"memo": f"{subject} {subject} {subject} {subject} {number}"},
            initial_state={},
            expected_state={},
            slices=(subject,),
        )
        for number in numbers
        for subject in subjects
    ]


class Exact:
    version = "exact.v1"

    def grade(self, receipt: Receipt) -> CaseScore:
        return CaseScore(
            case_id=receipt.case_id,
            family=receipt.family,
            slices=receipt.slices,
            success=(receipt.final_message or "").strip() == RIGHT,
        )


WORK = memos.SPEC, memos.SIMULATOR, Exact()
PRACTICE = cases((*SURE, *TORN), range(10, 14))
SEPARATE = cases((*SURE, *TORN), range(50, 54))


def prepared(place: Path, seed: int = 0) -> tuple[ModelManifest, Path]:
    """A tiny model that solves most kinds of task always, and the others half of the time."""
    from autonode_testbench.tiny import make_tiny_model

    task, shown = memos.SPEC.public_view(), []
    for case in PRACTICE:
        opening = opening_messages(task, case.inputs)
        subject = case.slices[0]
        for reply in (RIGHT, WRONG if subject in TORN else RIGHT):
            shown.append(Demonstration([*opening, {"role": "assistant", "content": reply}], []))
    manifest = make_tiny_model(place / "base", [json.dumps(vars(one)) for one in shown], seed)
    job = JOBS[Method.SFT](
        base=manifest.digest(),
        dataset_id="local",
        epochs=40,
        batch_size=4,
        learning_rate=2e-3,
        lora_rank=32,
        lora_alpha=64,
        save_every=1000,
        seed=seed,
    )
    start = manifest, place / "base"
    _, taught = teach(Method.SFT, job, Lesson(shown), start, WORK, place / "taught")
    return taught, place / "taught" / "model"


def practised(
    start: tuple[ModelManifest, Path],
    place: Path,
    helper: Any,
    choice: TaskChoice | None,
    seed: int,
) -> tuple[dict[str, Any], ModelManifest]:
    job = ReinforcementJob(
        base=start[0].digest(),
        dataset_id="local",
        steps=16,
        attempts=8,
        cases_per_step=2,
        batch_size=16,
        max_reply_tokens=12,
        warmup_steps=0,
        learning_rate=2e-3,
        save_every=1000,
        choice=choice,
        seed=seed,
    )
    lesson = Lesson(cases=PRACTICE)
    helpers = [helper(start[1], start[0])]
    metrics, new = teach(Method.REINFORCEMENT, job, lesson, start, WORK, place, helpers)
    return metrics, new


def solved(folder: Path, manifest: ModelManifest, helper: Any, tries: int = 8) -> dict[str, float]:
    """The share of attempts at separate cases that succeed, for the two halves of the work."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder)
    worker = helper(folder, manifest)
    worker.model = worker.base

    def sample(prompts: list[list[int]]) -> list[tuple[list[int], list[float]]]:
        return list(worker.sample(-1, prompts, 0))

    codec = Codec(
        render=renderer(tokenizer),
        tokenize=lambda text: list(tokenizer.encode(text, add_special_tokens=False)),
        decode=lambda ids: str(tokenizer.decode(ids, skip_special_tokens=False)),
        parse=lambda text, tools: (text, []),
        end_of_turn=tokenizer.eos_token,
    )
    asked = [case for case in SEPARATE for _ in range(tries)]
    made = collect(*WORK, asked, sample, codec, 0)
    found = {}
    for name, kinds in (("sure", SURE), ("torn", TORN)):
        mine = [one.score.success for one in made if one.score.slices[0] in kinds]
        found[name] = sum(mine) / len(mine)
    return found


def trial(seed: int, helper: Any) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        place = Path(folder)
        taught, where = prepared(place, seed)
        found: dict[str, Any] = {"before": solved(where, taught, helper)}
        for name, choice in (("in_turn", None), ("chosen", TaskChoice())):
            metrics, new = practised((taught, where), place / name, helper, choice, seed)
            found[name] = solved(place / name / "model", new, helper) | {
                "useful": metrics["practice"]["useful_groups"],
                "stopped": metrics["stopped"],
            }
    return found


if __name__ == "__main__":
    from test_local_path import InProcess

    for seed in range(int(sys.argv[1])):
        began = time.monotonic()
        print(seed, trial(seed, InProcess), round(time.monotonic() - began), "s", flush=True)
