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
- For a live system there are three parts. `Observer` sits in the customer's application and
  records tasks, tools, subagents and edited conversations. `Gateway` sits before the model server
  and records each request and reply. `Collector` carries both to the ledger from a background
  thread, through a file that survives an outage or a restart.
- The observer reserves the event numbers for each model request and the gateway uses them, so a
  request that never reached the gateway leaves a visible gap.
- Only fields the access policy allows are recorded, credentials are cut out, and a model's hidden
  reasoning is never copied. What was withheld, dropped or refused is counted.
- `reconcile_outcomes` brings in results and later corrections and names the work that was missed.
  `check_actions` compares recorded changes with the source system's own log.
- An attempt with a missing event, no recorded end, an unanswered tool call, no outcome or a
  revocation is not used for training.

## Datasets

- Tasks sharing a link (a person, or the same request text) form one family. A whole family goes
  to one split, and so does anything derived from it.
- If new data joins families in a way that would move one between splits, its tasks are excluded
  and counted as `family moved split`. Each dataset records digests of what ties its tasks to others,
  so this also holds for the same person or the same request in a later batch.
- `screen` sets aside doubtful tasks: planted instructions, the same work judged both ways,
  outdated outcomes, floods of one request and too much from one source.
- When a task has several attempts, its row holds the most recent one.
- `affected_by` lists every dataset, trial, model and release that depends on a task.
  `learned_from` lists the tasks behind a model.

## Evaluation

- Scores come from stored receipts, so they can be repeated without running a model. A receipt also
  holds what the systems looked like after each change, so the release judge sees a wrong change that
  was undone afterwards. `helpdesk.final_state.v4` does this. Earlier results used v2.
- Both models are scored on the same cases. The interval resamples whole families.
- `retained` checks older skills against a fixed reference model. Name each skill in the acceptance
  policy's `retention_checks`, and a release without a passing check is refused.
- `evaluation.people` handles work that a program cannot check. Reviewers get spreadsheets without
  model names, each in another order. Disputes go to someone who did not review the item. A judge
  model's answer counts only in categories where people agree and its errors were measured on their
  labels. Only simulated reviewers have used it so far.
- Every threshold must hold. A new critical error blocks a release however large the gain.

## Known limits

- Live capture has run only against a small service of our own, not a customer's system. The plan
  does not accept that as proof.
- A task that used subagents or an edited conversation is recorded but not yet used for training.
  Neither is one whose tools ran side by side.
- The observer is a Python library. Token ids are not recorded for streamed replies.
- Trace ids are passed on in OpenTelemetry's format, but existing traces are not read.
- The recorder's queue is in memory. If the process stops before `flush`, those events are lost
  and the attempt is excluded.
- Duplicate matching ignores case, punctuation and spacing. It does not find paraphrases.
- `screen` finds planted instructions by known phrases in English and Arabic. A new phrasing gets
  through, so a person should still look at samples.
- Rows are JSONL files. The role check is in `RowStore`, not in the file system, so trainers must
  not be given the directory.
- `affected_by` reports what to withdraw. It does not delete rows. The learning loop stops using a
  withdrawn request, but a model already in use stays until a person decides.
- The simulator runs in the same process as the agent. That is safe for models that only choose
  tool calls, not for agents that run their own code.
- Helpdesk cases are generated from a few templates. Results on them show that the engine works,
  not how a model would perform for a customer.
