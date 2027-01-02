# AutoNode Core

The engine that finds where a model fails on a workflow, trains a specialised open model, and
releases it only when independent evidence supports it.

All 14 packages of the engineering plan have code. The automatic loop notices a problem, trains a
candidate with every method that is allowed, compares them on the same cases, tests the best on a
sealed exam and releases it if it also solves more live work. A serious error takes it out of use,
however long ago it was released.

Not proven yet:

- The loop with every method, learning from corrections of recorded work, has run only with stand-ins
  for the GPUs and the experts. On real GPUs an earlier version has run with supervised training
  alone.
- No real model has stayed in use after an automatic release.
- Everything so far is simulated work. Nothing has been recorded from a real workflow.
- Never run on GPUs: word-by-word distillation, a second round of self-distillation, reinforcement
  learning with separate workers, and a comparison with a second base model.

## Set up

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -n auto --dist loadgroup
```

## Try it

```sh
cd examples/helpdesk
autonode check task-spec task_spec.json
autonode public-view task_spec.json
autonode dry-run valid/*.json --policy access_policy.json --identity capture --spec task_spec.json
```

`dry-run` checks records against a policy without storing anything.

## Layout

| Path | Holds |
| --- | --- |
| `contracts/` | The record types and upgrades from older schemas |
| `workflows/` | `TaskSpec`, which describes a workflow, its tools and its private fields |
| `policy/` | Field permissions, roles, release thresholds and the check on model requests |
| `store/` | An append-only ledger that applies the policy on every read and write |
| `environments/` | Runs an agent on a case with resets, faults and limits, and keeps a receipt |
| `capture/` | Records attempts without holding them up, and rebuilds them for training |
| `agents/` | Runs an agent that somebody else built on Core's cases, and repeats what it did |
| `data/` | Groups related cases, assigns splits, writes datasets, traces a withdrawn task |
| `evaluation/` | Grades receipts, compares two models on matched cases, applies the thresholds |
| `library/` | Asks experts about their decisions and keeps what they know: who said it, whether it holds, what depends on it |
| `rubrics/` | Marks written answers with points, and checks an AI judge against people's marks |
| `models/` | Pins a model's exact files, talks to a chat server, runs a model on many cases |
| `training/` | Supervised training, learning from a teacher (whole answers or word by word), self-distillation, reinforcement learning, explained corrections and expert preference |
| `selection/` | Explains failures, tries every permitted method and picks one, or keeps the model |
| `continual/` | Decides when to train again and runs the cycle, with a journal that survives crashes |
| `loop/` | Joins all of this at one customer: learns from corrections, routes live work, runs as a service |
| `portability/` | Packages a release for a customer and compares base models |
| `release/` | Bundles what was tested, rolls it out to a limited share and goes back if needed |
| `examples/helpdesk/` | Definitions and sample records for a helpdesk workflow |

All but the examples are in `src/autonode_core`, which contains no workflow logic. The simulated
helpdesk used to test them is separate, in `src/autonode_testbench`.

## Run the loop

`autonode serve module:function` looks after one deployment until it is stopped. The function is
code, because a workflow's simulator and judges are, and returns a `loop.Service`. It needs:

- a `Workflow`: the task definition, a simulator, one judge for tests and another for training, and
  how to tell kinds of request apart;
- a `Platform`, which starts the training and measuring jobs (`jobs/cycle_on_gpus.py` has one for
  Modal, and `loop.Here` runs them on the same computer);
- the access and acceptance policies, and a folder of sealed tests written by someone with no part
  in the training.

Point the agent at a `Gateway` with a `Door` behind it. The gateway records the work, and the door
answers with whichever model is in use. `Intake` takes what the customer's systems add: how each
request ended, what the systems held before and after, and what their experts would have done.
`tests/test_live_loop.py` puts all of it together.

## Without a GPU

`pip install -e ".[local]"` adds what is needed to train and run a model on one computer. The same
`TrainingJob`, `train` and `export` are used as on the GPU workers, and `LocalEngine` takes the place
of the server. `tests/test_local_path.py` goes through all of it with a tiny model, in about a
minute. A real model needs far more memory and time.

`pip install -e ".[local,dev]"` and then `python tools/small_run.py` shows the live page with a
real small run on it, from the first missed requests to the release.

## GPU jobs

Files in `jobs/` run on Modal, started from GitHub Actions. Pushing a branch named `run/<job>` runs
`jobs/<job>.py` and spends credits. Each job has a time limit that caps its cost. A full cycle takes
longer than one GitHub machine lasts, so the next one carries on from its files.

Measured results are in [docs/results.md](docs/results.md).

See [docs/contracts.md](docs/contracts.md) and [docs/evidence.md](docs/evidence.md) for the rules
these enforce and their known limits.

Every job checks itself, because a job that is cut off can cost as much as one that works:

- After five minutes of real work it prints how long everything will take and what it will cost at
  Modal's list prices. If that is more than 1.2 times the time it has, it stops there.
- A job that shows no progress for 15 minutes is cancelled.
- A release gives up after ten minutes if outcomes come in too slowly to finish within its hour.

A new GPU function needs `@watched(<its timeout>)`; a test checks that. Work the code cannot count,
such as loading a model, is not in the estimate.
