# Contract rules

## Records

- Records are never edited or deleted. A correction is a new record with the next `revision`
  that names the one it `supersedes`.
- A snapshot pins the outcome ids it used. Later corrections leave it unchanged.
- "Current at a cutoff" uses the ledger position, not `created_at`, so a backdated correction
  cannot enter an old experiment.
- Sending the same write twice returns the stored record. The same key with different content is
  a conflict. The key is the source reference for a task, and the attempt and sequence number
  for an event.
- An outcome observed after its due time is kept and can be identified with `is_late`.

## Permissions

- A field without a grant is denied. Unknown field names and uses are errors.
- Private fields can never be granted for training or for a teacher.
- Each identity has one role:

| Role | Writes | Cannot read |
| --- | --- | --- |
| reader | tasks, events, outcomes, revocations | private evidence, training and release records |
| curator | snapshots, datasets | private evidence, trials, evaluations, releases |
| trainer | trials | tasks, events, outcomes, private evidence, release and retention data, releases |
| evaluator | private evidence, evaluations | nothing |
| releaser | releases | tasks, events, outcomes, private evidence, snapshots |

The engineering plan names reader, training and release identities. The evaluator is separate so
that the trainer cannot reach the answers. The curator is separate because building the splits
means reading every task, including those that end up in the release test.

## Schema upgrades

Each migration moves one version forward. Something the old schema did not record becomes
unknown, never a guess. The original's digest is returned with the upgraded record.

Event version 1 exists only to prove this mechanism. No system ever produced it.

## Known limits

- The ledger is SQLite. PostgreSQL with row-level security is still to come, and must pass the
  same tests. Until then, isolation relies on callers using the ledger and not the file directly.
- An `Identity` is a name and a role, not a login. Deployment must authenticate callers.
- The model request check finds private field names and copied private values of 8 characters or
  more. It does not find paraphrased or encoded answers.
- `acceptance_policy.example.json` holds placeholder thresholds taken from the plan's worked
  example. Nobody has approved them.
