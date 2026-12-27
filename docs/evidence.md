# Attempts, datasets and evaluation

## Running attempts

- Every attempt starts from a fresh copy of the case. A tool that fails partway changes nothing.
- A timeout can happen before or after the tool took effect. The agent is not told which.
- The agent sees the public task, its inputs and its own history. It never sees the state, the
  expected answer or the planned faults.
- A recording has no answer for an action nobody took, so it cannot be used for reinforcement
  learning. `verify_simulator` compares a simulator with recordings, tool by tool.

## Capture

- `record` only adds to a bounded queue in memory. `flush` writes, outside the live path.
- If the store is down and the queue fills, events are dropped and counted. The gap keeps that
  attempt out of training.
- An attempt with a missing event, no recorded end, an unanswered tool call, no outcome or a
  revocation is not used for training.

## Datasets

- Tasks sharing a link (a person, or the same request text) form one family. A whole family goes
  to one split, and so does anything derived from it.
- If new data joins families in a way that would move one between splits, its tasks are excluded
  and counted as `family moved split`.
- When a task has several attempts, its row holds the most recent one.
- `affected_by` lists every dataset, trial, model and release that depends on a task.

## Evaluation

- Scores come from stored receipts, so they can be repeated without running a model.
- Both models are scored on the same cases. The interval resamples whole families.
- Every threshold must hold. A new critical error blocks a release however large the gain.

## Known limits

- The recorder's queue is in memory. If the process stops before `flush`, those events are lost
  and the attempt is excluded.
- Duplicate matching ignores case, punctuation and spacing. It does not find paraphrases.
- Task text is not screened for prompt injection.
- Rows are JSONL files. The role check is in `RowStore`, not in the file system, so trainers must
  not be given the directory.
- `affected_by` reports what to withdraw. It does not delete rows or stop a release.
- The simulator runs in the same process as the agent. That is safe for models that only choose
  tool calls, not for agents that run their own code.
- Helpdesk cases are generated from a few templates. Results on them show that the engine works,
  not how a model would perform for a customer.
