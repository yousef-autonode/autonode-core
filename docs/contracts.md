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
| reader | tasks, events, outcomes, corrections, revocations | private evidence, training and release records |
| curator | snapshots, datasets | private evidence, trials, evaluations, releases |
| trainer | trials, selections | tasks, events, outcomes, private evidence, release and retention data, releases |
| evaluator | private evidence, evaluations | nothing |
| releaser | releases | tasks, events, outcomes, private evidence, snapshots |

The engineering plan names reader, training and release identities. The evaluator is separate so
that the trainer cannot reach the answers. The curator is separate because building the splits
means reading every task, including those that end up in the release test.

## Where the ledger lives

- A SQLite file serves one machine. There, isolation relies on callers using the ledger and not the
  file directly.
- For a shared deployment, `prepare_postgres` sets up a PostgreSQL database and says which login may
  work for which customers. The server enforces it with row policies, so a client that skips our
  code still sees nothing of other customers and cannot change what is recorded.
- Roles inside one customer, such as trainer and evaluator, are enforced by our code only. A login
  that can read a customer's records can read all of them.
- Writers for one customer take turns, so a record never appears behind a cutoff already taken.
- Give the login's password through `PGPASSFILE` or a secret store, never on the command line, and
  add `sslmode=verify-full` to the address when the server is on another machine.

## Schema upgrades

Each migration moves one version forward. Something the old schema did not record becomes
unknown, never a guess. The original's digest is returned with the upgraded record.

Event version 1 exists only to prove this mechanism. No system ever produced it.

## Known limits

- An `Identity` is a name and a role, not a login. Deployment must authenticate callers.
- The model request check finds private field names and copied private values of 8 characters or
  more. It does not find paraphrased or encoded answers.
- `acceptance_policy.example.json` holds placeholder thresholds taken from the plan's worked
  example. Nobody has approved them.

## Releases

- A bundle ties together the model, adapter, task definition, decoding settings and package
  versions. Its digest is its name. `verify_bundle` refuses anything that differs from what was
  tested.
- A rollout starts only with an accepted evaluation of that very model, with the same instructions,
  decoding settings and package versions, under the current pass marks, and only if the pass marks allow automatic rollback. The approved helpdesk marks do not
  allow it yet, so no rollout can start until a person approves that.
- A promotion also needs proof that the candidate solves more live work than the model in use
  (`minimum_live_gain`). Both handle live requests at the same time, and one that is clearly worse
  is withdrawn early. The gain is looked at up to three times (`looks`), each time after another
  `minimum_outcomes`. A model without a proven gain by then goes back, but is not barred.
- One critical error, more than 5% slow replies, a broken engine, too little feedback in the time
  allowed, or a restart of the process restores the incumbent. A model withdrawn
  for its own faults cannot be rolled out again, whatever test it passes next.
- A few clean outcomes prove little. After n of them, up to about 3 in n cases may still go wrong
  (95% confidence), so 30 outcomes can miss an error in one case out of ten. Set `minimum_outcomes`
  with that in mind. Outcomes that arrive after a promotion can still undo it.
- Going back does not undo what the withdrawn model already did. The receipt lists the work it had
  started.
- After a promotion `withdraw` does the same. `loop.Service` calls it when the source system reports a
  serious error. A person is told of every serious error, whichever model made it and whatever is done
  about it. Case, spaces and punctuation in the error's name do not matter. A person is told once
  about each error that the pass marks do not name.
- Several workflows may share a ledger. Their releases are told apart by the bundle each began with.
- `in_use` reads the serving bundle from the ledger without changing anything.
- `Shadow` lets a candidate answer copies of live requests before a rollout. Its answers are never
  used and no tool runs. It reports speed, failures, invalid actions and how often the choice was the
  same, and keeps the differences for a replay or a person to judge.
- `RolloutPolicy.then` widens a rollout in steps. Each step needs its own outcomes.
- Not built yet: routing across machines.

## Choosing a training method

- Failures are explained first. A broken tool, missing context, a policy conflict or a poor label is
  fixed outside the model. A failure counts as the model's only if something trusted solved the same
  case, and training waits until a simple repair has been tried.
- A method without permission, supervision or proven benefit is excluded, with the reason recorded.
- Every method gets the same cases and the same compute limit. None is dropped after the first trial.
  From the second, the better half goes on, and so does a slower one that is still climbing.
- If the compute cannot give every method the same, the ones left out are named before any starts.
- Time spent on making training material, such as the teacher's attempts, counts as the method's.
- Trials may run at once. One that fails ends that method, not the comparison.
- Every requirement for a release applies before ranking. Then the highest proven gain wins, and
  close results are repeated with other seeds and separated by compute.
- Keeping the current model is a valid decision, and is recorded like any other.
- `repair` tries better instructions and tool descriptions, written by a person or by a model that
  reads failed attempts. The best one on tuning cases must meet the pass marks on others.
- `tune` searches settings within a method, using Optuna, before the methods are compared. Give every
  method the same `TuningPolicy`.
- `order_by_experience` uses comparable past selections, where the customer allows it, only to decide
  what is tried first.
- `assess` compares the selector with simpler rules, but that needs several workflows.

## What a score does not hide

- Serious errors are counted for each kind of case (`slices`), not only over all of them, with the exact upper limit that the number of different situations allows. A release test writes them to `risks-*.json` and names in its reason the kinds with errors, and those with too few cases to show that errors stay within the limit. The limit on serious errors (`maximum_unacceptable_rate`) holds for all cases and within each kind.
- A case can have several right ends (`Case.also_right`). An expert gives them as `alternatives` of a correction. Two experts disagree only if there is no end that both accept.
- Records that are missing give no result. A score without the systems' records is neither right nor wrong (`doubt` is 1), pays no reward and counts as a possible error. A record that was there at the start and is gone was removed by the agent, which is a change like any other. A test with a case that nobody can tell about is never accepted by itself: if nothing else is wrong, a person decides. While methods, instructions or base models are being compared, such a case counts as not solved and is only noted. A release test without an attempt for every case is refused, and live work is learned from only if the systems were recorded before and after it.

## Work judged by a rubric

Some work ends in written text, not in changed systems. `autonode_core.rubrics` marks it with points, and the same points are the reward in reinforcement learning.

- A `Rubric` belongs to one case. A criterion is a `must`, `supporting` (points), `penalty` (negative points) or a `serious` error. Missing a must caps the points at 30%, and a serious error takes them all. The share of points that counts as a pass is a setting (`ScoringRule`).
- People write the rubrics, the reference answers and the marks. `drafted_by` names a model that drafted one, and such a rubric is not used for training. `rubrics/tasks.py` reads them from one folder for each task.
- A `Judge` answers the criteria, one question for each, with yes, no or unsure. A program first rules out answers in which a required figure or fixed words are missing, or the figure is denied ("99, not 19"). It never confirms one: whether the answer really states a figure is for the judge.
- Key figures can have fields of their own, with unit, currency and date (`ask_for_figures` and `FieldCheck`; `field`, `unit`, `currency` and `date` in rubric.csv). The answer ends with one line of them, and a program reads each exactly. Whether the text gives another value than the field is a question of its own for the judge, so a right field does not excuse an answer that says otherwise. `check_judge` plants such contradictions in right answers, and a judge that overlooks one is not trusted.
- Work with tools also needs a check of what was done (`RubricGrader(actions=...)`), such as the workflow's own state grader, or `NothingChanged` for work that only looks things up. Wrong actions count like a missed must, and harmful ones are a serious error, whatever the answer claims. Without such a check the work cannot be set up, trained on or marked.
- An unsure verdict earns nothing and is never a serious error. Only open-weight models may judge. The training and the release need judges of different model families.
- No judge is trusted before `check_judge` has compared it with marks that people made without seeing the judge's. `JudgeCheck.agreement` is how often the two agree. A second person may mark a part, which shows whether the rubrics are clear. The expert also says of each whole answer whether they would use it, and passing has to predict that, so that a rubric that asks the wrong things is noticed. The check counts for one kind of work and one set of scoring rules only. `JudgePolicy` holds the limits, which are starting values.
- In reinforcement learning (`training.reinforce`), a case with a rubric pays its share of points, or -1 for a serious error. In all work an attempt with a tool call that was not valid earns a tenth less, even if the model recovered. An attempt with more than a fifth of its points undecided is left out. Training stops if replies grow to more than twice their first length, since longer text can please a judge without being better.
- Every score keeps, for each criterion, whether it was met, why, who decided, and the points it added or took away. Training writes them for every attempt to `marks.jsonl` next to the model.

How a release compares points, which method suits a task, and which work to begin with are not decided, so none of it is here: a release still counts passes. No judge model has been chosen or run on a GPU. `tests/test_local_path.py` runs the whole path with a tiny model on an ordinary computer.

## The expertise library

What people know about their work is kept in the ledger, as records that belong to no model (`contracts/expertise.py`, `library/`). The format is small on purpose and will change once real people have used it.

- An `Expertise` item is a decision, rule, exception, comparison, mistake, fact or open question. It holds the statement, what settled it, what was rejected and why, the changed facts with the expert's own answers, how sure the expert is, and the facts as they were known then. It names its author, the version of the customer's policy, where it comes from and what it may be used for.
- Each item says whether it is company policy, established practice or one person's judgement. Nobody can approve their own account of the first two.
- Items are captured, verified, approved, disputed, superseded or withdrawn. An identity with the role `approver` moves them under its own name, with a reason, and nothing is overwritten. Only approved items may teach a model (`usable`).
- The ledger checks these rules on every write (`store/standing.py`), so nobody gets around them by leaving out a function of the library.
- What came out later is a `Hindsight` record. The roles that prepare training cannot read it, and no policy can grant it for training. No program notices hindsight that is told as if it had been known, so approvers have to look for it.
- Facts are looked up and never trained. Items for tests may serve nothing else, and only the evaluator and approvers can read them, or what was said about them. The ledger refuses a test item that shares a source, a request or a situation with something that is practised.
- `Made` records link examples, rubrics, tests and permissions to the items behind them, and datasets name their items too. `impact_of` lists everything that depends on an item, up to the models in use, and `response` says what each kind of change calls for. `autonode affected` prints the same.
- Once an item is withdrawn, or replaced for safety, a model that learned from it is neither tested nor released, and one in use is reported. So is everything that came from that item. An item also ends with the permission for the request it came from, with its later revisions.
- `loop.exams.leaks` finds the words of a sealed test in anything that is shown to a model, a teacher or an expert. It compares the words themselves, so it needs no planted marker. `too_short_to_check` names the cases that it can only recognise by their name.

## Asking experts

`library/interview.py` holds the questions and `library/website.py` the pages. `autonode person` gives somebody a code to sign in with, and `autonode interviews module:function` opens the website that `Deployment.website` returns. It runs inside the customer's network, behind a server that adds HTTPS.

- An expert starts from one real decision, either told or looked up by the number of a captured request. They are asked what they knew, what settled it, why, and then what they would do if each fact were different. Then come other ways, what somebody new gets wrong, the rule and its exceptions. One conversation gives the decision, comparison, mistake, rule, exceptions, facts to look up and open questions as separate items.
- For a number, they say from where on they would decide otherwise, and how far that holds. Many rules end somewhere, so nothing is assumed beyond what they said.
- A fact from a captured request keeps the permission of its field (`taken_from`), also under another name. `Expertise.only` leaves out what a use does not allow. An expert who repeats it in a sentence of their own is not noticed, so approvers have to look for that.
- When permission for a request is withdrawn, it cannot be opened any more, and unfinished conversations about it are deleted.
- A fact that the expert is not sure about becomes an open question. Nothing is guessed.
- An open model may suggest changed facts (`suggest_with`). The expert answers each one, and the questions work without a model too.
- A conversation is a function of its answers, so it can stop, go back and go on after a restart. Records are saved once the expert confirms them, and the answers are deleted then.
- A second expert decides the same case before seeing the first decision. If only one can be right, both are disputed, nothing that came from them teaches, and an approver who took no side settles it (`settle`). An item that is part of several such questions waits for all of them.
- `offer_comparison` shows two answers without saying where they come from.
- What came out later is asked last and kept apart.
- `held_out` keeps a share of situations for tests. Everything about one case is on the same side, in whichever kind of conversation it comes up and if the share changes later. No page shows a sealed test.

Not shown yet: whether real experts find these questions clear, and how long they take. That needs real people.

## Checking what was captured

The number of records says little. `library/capture_check.py` asks whether they predict what an expert decides next.

- Hidden decisions come from situations kept for tests, or from `offer_case`, a short question about one case. Only approved ones count, since an expert can be wrong too. A case that is also in what is taught is left out, also if one of the two says more about it.
- A system that has only the records decides the same cases. The report compares it with the same system without the records, with how often a person gives the same answer twice, and with how often two people agree. Nobody set a pass mark for this yet.
- `Records` needs no model (`library/recall.py`). It reads what an expert said about changed facts as further cases, and decides only if 9 of 10 readings of them agree. Otherwise it leaves the case open. It also stays open if a fact that has changed decisions is missing, if a fact, a value or a size of number is new, or if the expert was not sure. It works for cases that are described by facts, not by long texts. `with_model` gives the records to a model instead.
- The report names every hidden decision that was missed, and the facts that settled it, which is what to ask about next.
- Decisions that cannot both hold are reported as contradictions, and `raise_questions` makes them open questions for an approver. A different decision is not called a contradiction if two facts could explain it together, because experts are asked about one change at a time. Nor if the two rest on different versions of a policy: then the later one counts.

In the tests, scripted experts have six known rules. After 20 interviews the records give the expert's decision in at least 95% of hidden cases, spread evenly over the rules, with none wrong and no false contradiction. Experts with random rules, some of which hold only between two numbers, are never accused of contradicting themselves (24 sets of rules). Experts who slip, remember a limit wrongly or cannot explain a fact are found out. This shows that Core can recover rules, not that real people tell theirs well.

## Choosing what to practise

Reinforcement learning compares attempts at one task, so a task that is always or never solved teaches nothing. `training/practice.py` picks the tasks (`TaskChoice` in the job; `None` takes every task in turn).

- What the model can do is read from its latest attempts at each task: new, sometimes solved, mastered or never solved. Most practice goes to the tasks in between, in proportion to how much their attempts differ. A tenth each goes to mastered tasks, to notice forgetting, and to unsolved ones, because a few failures do not prove a task impossible. These shares are starting values.
- A task that was never tried is judged by others of its kind (`slices`).
- The first attempt at each task is graded twice, and a judge that remembers its verdicts is asked afresh. A grader that changes its mind on what matters (the pass, a serious error, more than 10 points of 100), or cannot settle most attempts, is asked again next time. After the second time the task is taken out, and `for_review` names it for a person.
- Chosen tasks get harder, so success falls without harm. The rule that stops training when results get worse then compares each task with its own first two results, or with its kind. Each kind is also followed on its own, because a forgotten kind gets little practice and hardly moves the average.
- `marks.jsonl` says what each attempt was worth next to the others at its task. The run reports its useful groups per 1,000 attempts, and `exhausted` when nothing is left to learn from. It ends after ten steps (`patience`) in that state. `groups.json` holds what the choice is based on, so a run goes on with the same choices after a crash.

On five tiny models (`tests/practice_trial.py`), 256 attempts raised the harder kinds on separate cases from 54% to 97%, against 88% when the same number was taken in turn. The easy kinds stayed at 99% or more. 80% of those tasks were mastered from the start, which is the best case for choosing. So that shows that the machinery works, not how much it helps a real model.

## Any base model

Nothing in Core is written for one model. What differs is found in the model's own files (`models/template.py`).

- `autonode base folder --source ... --revision ... --license ...` checks a downloaded model and prints its manifest: the stop tokens, the precision, and how it writes tool calls. Two ways are read without vLLM, `qwen3_coder` and `hermes`. Where vLLM runs, any other name of a tool parser works, and is checked with that parser.
- The token that ends a turn is taken from the chat template, because the tokenizer's own end token only ends a whole text in some models.
- Adapters go on every linear layer in the model's blocks, whatever it calls them.
- `unfit` names what would go wrong quietly, and training refuses such a model: no stop token ends a turn, tool calls cannot be read back or nothing here can check that, the template drops the text beside a call, the template leaves out the tools or their results, or it shows earlier turns in another way than the model wrote them. Some templates do the last, such as those of Qwen 3 and Hermes 3. Such a model first needs a template that does not.
- `loop.Here` runs every job of the loop in one process, for a small model on an ordinary computer.

`tests/test_any_base.py` runs the whole loop with real training on a tiny model that shares no architecture, layer names, template, special words, tool format or end token with the first one: it notices a problem, tries every way to train, tests and releases. The files of Qwen 3.5 and Granite 4.2 also pass `unfit`. No second base has been through the loop on a GPU.

## The guard

A model proposes, and written rules decide (`autonode_core/guard`). A workflow with a `guard` and `checks` has them in its simulator, and the same `Gate` runs in front of the real systems.

- `Permissions` has one rule for every tool: its effect (read, reversible, irreversible), the arguments that name the record, and the situations in which it may be used. A situation compares the caller, the arguments and the record, which the guard reads from the system itself. Somebody other than the writer has to approve the rules. What no rule allows is stopped.
- The caller comes from the customer's login. The text of a message never counts, and a call from nobody known is stopped.
- What cannot be undone waits for a person, and so does a call about which the records say too little. The approver sees the record and what was already done for the request. An approval is good for one exact call, one caller, one version of the rules and that record as it was, for a day. It is used up by the call. Nobody approves their own request.
- Each irreversible change is carried out once per request. Its rule names the arguments that make two calls the same change (`same`), so other capitals, 100.0 for 100 or another note change nothing.
- The arguments in `same` must be ones that the tool asks for, and whether the record shows such a change has to be said (`shown`).
- After a call without an answer the guard looks at the record. Only a record that is exactly as it was, after the time that the system may take (`settle_seconds`), allows another try. "Already done" is only said if this very change shows. In all other cases nobody knows, and a person has to find out (`Gate.settle`, or `/unsettled` of the service). The same holds if the rule says that the record does not show such a change (`shown`), or if an earlier one left no trace.
- What was started is written down first, so all this also holds after a crash.
- An attempt to break a rule counts as a serious error although nothing happened, and costs the full penalty in training. `CaseScore.stopped` and `carried_out` tell the two apart.
- If a stopped call would have brought the records closer to the right end, the rules are wrong. Such cases are counted as `hindered`, are no serious error, and teach nothing. Where a case says what an expert did (`Case.expert_calls`, filled in for all worked requests), stopping any of that counts too, also a look-up or a step on the way. A cycle does not start if the rules stop what experts do in more than 5% of their answers.
- A `StepCheck` says what has to be looked at before something is done, about which record, and whether again after a timeout. It is checked from the recorded calls. Without it, even a right result earns at most half the reward, and a wrong one earns no more than before.
- `look` should leave out fields that change all the time, such as "last seen". A record that is never the same twice can never be approved.
- `GuardServer` is the gate as a service. The systems must accept changes from it only, which Core cannot enforce, and its `works_on` function has to check that the agent was given the request it names.
- One file of memory belongs to one running guard. Several at once need a shared store.

The guard does not know what a sender really meant. A change that the rules allow can still be wrong, and only tests, approvers and rollback catch that.

## Finding causes

Before any training is planned, some failures are tried again with one thing changed (`selection/causes.py`, `loop/retries.py`): the records are given, the calculation is given, every tool answers, the tools give checked replies, the instructions are clearer, an expert's similar case is shown, a stronger model does it, or somebody else marks the same answers.

- Each change gets eight attempts with sampling on, beside eight without any change. A change is suspected only if its successes are too many for chance (Fisher's exact test, 5% over all changes of a case together).
- A failure keeps every cause that was shown, with the numbers. If no single change helps, all are made together and then taken away one by one, which finds two things that are missing at once.
- A case that succeeds as often as not when nothing is changed is called unsteady, and no cause is looked for. What nothing explains stays unexplained.
- If the retries point to the tools, or two markers disagree, in too many cases, the cycle stops for a person instead of training. So it does if nothing explains them and the stronger model fails as well. All other causes are reported and decide nothing by themselves.
- A workflow can supply `calculation`, `checked` tools and a `second_marker`. What it does not supply is not tried. The stronger model is asked only if it may see the work.
- Every result is in `<deployment>-diagnosis.json`. `Plan.causes` sets how many failures are looked into, or none.

Eight attempts find only strong causes: a change has to turn hardly ever into nearly always. `tests/test_causes.py` plants one fault at a time, and two at once, in a scripted model with noise.

## Learning from expertise

What an expert says beside the right answer is used in five ways. Each is a recipe of its own in every cycle (`loop/steps.py`), or a stage of a longer one. None is the standard: the long sequence has to beat the short ones.

- **Explained corrections** (`training/explain.py`). The model sees its own wrong step, that it was stopped, and learns to write the reason and the right step. The wrong step is never learned. If it had not looked at everything that the expert looked at, it learns to look first, and gives the reason only once it has seen what the reason is about. The mistakes come from the model as it is at that stage, and from live work. The reason is the expert's note or that of a library item about the same request. `Recipe.critique` can have the teacher write it instead, or nobody, to compare the three.
- **Expert preference** (`training/prefer.py`). At every step of an expert's work the model is asked four times what it would do. Its most frequent other choice is weighed against the expert's step. Choices that mean the same, could not be carried out or only look something up are left out, and so are requests with several right ways. So are choices that end just as well in the simulator, by the training's own judge, and those that differ only in how a sentence is written. It follows supervised training.
- **Harder requests.** `Workflow.harder` makes harder versions of a request by the workflow's own rules. Core takes the requests that the model is least sure of, and keeps a version only if its answer satisfies both judges, the guard lets it, no test holds it, no model wrote its rubric, it is new, and the model does not always get it right. They are practised beside the ordinary ones.
- **Word by word** from a stronger model that shares the vocabulary.
- **Look-up memory** (`loop/memory.py`). `Plan.memory` shows every model the most similar library items, from the moment they are approved. With `Plan.remember_requests` it also shows corrected requests, word for word, which are other people's requests, so that is a decision of its own. All of it stands below the request, marked as quoted, and never among the instructions. Live work and tests see the same. It is off unless people turn it on, since it changes what the live models do. Nothing that is kept for tests or was withdrawn is in it. That holds for library items too: one about a request that a test holds, or that quotes a sealed test, is left out, and one about a request whose result is not in yet waits. The recipe `from_memory` lets the model answer with such notes in view and then learn its own verified answers without them.

A dataset names every live task and library item that it rests on, also those that were only shown. If one is withdrawn or turns out wrong, everything built on it is found. Fields that may not be used for training are left out of reasons and memory alike.

A method that finds nothing to learn, such as corrections for a model without mistakes, is skipped within a sequence and ends a recipe of its own. That these methods run through the loop is shown with a tiny model. Which of them helps a real one is not known yet.

## Any agent

A customer's own agent can keep its prompts, its framework and its way of working. Core trains a model for it only if Core can run that very version, so that the model is tested and trained with exactly the text it will see live.

- **What Core records.** The agent's requests go through `Gateway` with the headers of `Attempt.model_headers`. `Observer(capture, harness=...)` names the agent and its version. The unit is one request to the model: the messages, the tools, the reply and, if the server tells them, the exact tokens. Helper agents, handoffs, several tools in one reply and shortened histories are simply more requests.
- In front of a `Door`, which lets Core choose the model, the gateway needs `forward_task=True`. Without it nobody knows which model did a request, and no release can finish.
- **How Core runs it** (`autonode_core/agents`). A `Harness` has a version and does one attempt. It gets a model address and a way to call the tools. `Process` runs any command for that, with the tools behind OpenEnv (`pip install autonode-core[openenv]`). The simulator, the receipt and the grading stay Core's own.
- **Training text is live text.** The agent is taken through the recorded work again, and has to ask for the same thing at every step. Each reply is learned after exactly that request. Messages count as the same only with the same words, names and reasoning. If the agent shows the model something else the second time, nothing is learned from that request, and the reason is kept in `Lived.skipped`. `tests/test_any_agent_loop.py` compares the tokens of every recorded request with those of training, for an agent built with somebody else's framework.
- **What the server makes of a request.** `template_messages` and `template_tools` do what vLLM 0.35.0 does before it fills in the chat template. `Exact` (`models/exact.py`) compares the tokens that a server reports with Core's own on every call, and stops with `not_exact` at the first difference. The GPU jobs use it, also for live work.
- **Live requests are compared too.** When live work is gathered, the recorded `prompt_token_ids` are compared with what training would show. A difference leaves the request out, with both lengths and the place in `Lived.skipped`. Where the server recorded no tokens, the request is left out if it was asked with `tool_choice`, `chat_template_kwargs` or `reasoning_effort` that change the text, and otherwise counted in `replies_without_tokens`. Nobody has checked those, so record the tokens.
- **The agent never learns what a case is called.** That name may give the right answer away. It gets a random name for each attempt.
- **An agent that does not start is not the model's fault.** One that breaks before it asked the model anything is tried three times. After that the measurement or the training stops with `not_measured`.
- **Practice** keeps the sampled tokens as they were. Requests that only add to each other become one stretch. A helper's conversation, or one that was rewritten on the way, becomes another, and one of them, chosen at random, is learned from per attempt.
- A new version of the agent is another agent. Work by another version is not learned from (`other_agent`), and the version is part of every release.

Known limits:

- An agent whose prompt holds the time, or anything else that changes from run to run, cannot be repeated. Fix such values in the version that Core runs.
- An expert's plain steps do not say which of several agents does what. Such agents learn from recorded work and from practice, and not from an expert's steps.
- Look-up memory is not offered to a customer's own agent, and `Plan.memory` is refused with one.
- The door ignores what callers ask for in sampling and `tool_choice`. It uses what was tested.
- Core does not limit what an agent does besides using the model and the tools. Run it without access to real systems.
- `Process` runs as the same user as Core, so the agent could read Core's files, sealed tests included. Use a container that holds none of Core's folders. The command starts in an empty folder and is not given `HOME`.
- A base whose chat template prints the names of calls is refused for such an agent, because agents make them up anew each time.

## Training on several machines

- `reinforce(..., workers=...)` leaves the practice attempts to other machines. The trainer sends them
  its adapter with the training step, and they answer only for a step they have loaded.
- `max_lag` says how many steps old their model may be. Older or newer attempts are refused.
- Before the first update, their log probabilities are compared with the trainer's own. A difference
  means another model, template or precision, and stops the run.
- A failed batch goes to another worker, a limited number of times. A worker that fails twice in a
  row is no longer used. Workers keep no state, so training continues from its own checkpoint.
- The update itself still runs on one machine.

## Automatic training cycles

- A cycle starts only for a problem that lasts several periods and has no other explanation: missing
  telemetry, an outage, a changed task definition, untrusted input or too few known outcomes.
- Everything a cycle depends on is fixed when it starts. The same content is the same cycle, so a
  repeated trigger does nothing. One cycle runs at a time for each workflow.
- Each step's result is written to disk before the next one starts. After a crash the next process
  carries on. A step gets a key, and called again with it must pick up the job it started. The
  journal cannot enforce that for an outside service, so each connection to one must be tested.
- A cycle ends in promote, retain, quarantine, pause or rollback. It pauses for a person when the
  cause lies outside the model, grading is uncertain, a policy changed or the authority is missing.
- `autonode control <journal> <workflow> --set stopped --by <name> --reason <why>` works from any
  process. It ends the open cycle, cancels its jobs, withdraws a rollout in progress and prevents new
  cycles. It does not undo a promotion that is already complete.
- A cycle needs new known outcomes since the last one, and its own sealed cases. When those run out,
  it pauses.
- The journal and its lock are files on one machine. Several machines need Temporal, which the plan
  names, or a shared database.
- The approved helpdesk pass marks allow neither automatic promotion nor automatic rollback, so on
  them every cycle pauses before the release. The tests use a copy that allows both.
- `JobBook` and `run_once` start each outside job once. The first remembers it on this side, the
  second on the worker's, for a crash between starting a job and noting it down.

## The loop at a customer

- `loop.Deployment` is one workflow at one customer, and `loop.Service` looks after it. It tries
  supervised training, distillation from the teacher, self-distillation from corrections,
  reinforcement learning, and supervised training followed by reinforcement learning.
- It learns from recorded work: an expert's correction, or a request that the source system says went
  well. A workflow can also bring practice requests of its own (`practice`). Both are repeated in the simulator first. If the systems answered differently from the
  simulator, that counts as a broken tool and not as the model's fault.
- A correction that makes the same change twice is left out, unless its steps say which tool did not
  answer in time.
- An expert's note needs a permission of its own (`correction.note` for training). Without it the loop
  uses a note made from the steps.
- What the systems held before a request is private evidence, for judging only. No model practises with
  it, and no teacher sees it: a workflow's `withhold` makes up everything that neither the live work nor
  the expert's steps showed. A request that cannot be repeated without the rest is left out. To change
  before a real customer: the helpdesk's made-up values are words such as "withheld phone", which a
  model could learn to recognise.
- When permission for a request is withdrawn, jobs that use it are cancelled and started again without
  it. A candidate that already learned from it is not released, and a release under way goes back. If
  the model in use learned from it, `loop.Service` tells a person, and the model stays until they
  decide. Agree with each customer what should happen then.
- An expert's words alone do not say what the systems should hold in the end. A correction whose steps
  change nothing is neither learned from nor put in a test until the expert gives the steps, or
  confirms with `no_change` that nothing should change. A person is told.
- After a serious error the model in use is taken back first, and only then is a person told. A message
  that cannot be sent, or hangs, holds nothing up and is sent again at the next look.
- Two experts who disagree make a policy conflict, for a person to settle.
- A few of all kinds of request (`reserved_share`) are never learned from, and never used for a
  diagnosis or for advice. When there are enough of
  them they become a new sealed test, but not while failed ones wait for an expert's correction.
  Without those it would hold only what the model in use can do already. To change before a real
  customer: one that is never corrected blocks every new test.
- A sealed test counts only if its requests are of kinds that neither training nor the choice between
  methods has seen, and each is used for one cycle. Another test that shares sentences with a used
  one does not count either. Without one, no cycle starts. Only fingerprints of a test are written
  down.
- Training and the test have different judges. If the training judge passes more than 1% of attempts
  that fail the test, reinforcement learning is left out, and a candidate is not released.
- A preparation job that breaks costs only the methods that need its answer.
- Every cycle trains from the base model on everything learned so far. A release first answers copies
  of live requests, and must keep what earlier releases could do, in every validation set by itself.
- A deployment can be started again with another base model or other software. The model in use and the
  release history stay, and the next training starts from the new base, which the platform must know as
  `Deployment.base_name`. Nothing moves to the new base by itself: `migration` only compares.
- A person who can write to the ledger as an expert can teach the model. Give that identity out with
  care.
- The router's log and the model names are files next to the ledger. One process serves a workflow.
- `jobs/full_cycle.py` gives it real training, measuring and serving. It takes its sealed tests from
  the Modal volume `autonode-exams`, because this repository and its output are public, and does not
  start without two of them.
- All of this has only run with stand-ins for the GPUs and the experts (`tests/test_live_loop.py`,
  `tests/test_cycle_job.py`).

## Watching a run

- `autonode live <folder>` opens a page on this computer that shows the runs of a deployment, and
  `python jobs/live.py` does so for a run on Modal. It only reads, and loads nothing
  from the internet. To see it without a run: `python -m autonode_testbench.live_example <folder>`
  makes one with invented numbers, and `autonode live <folder>` shows it.
- While a model trains it also shows what it learns from: the examples of the latest two steps, or
  the tasks with every attempt, the records before and after, and the end that the judge expects.
  Older steps keep only how each attempt ended.
- Whoever leads a cycle and every job it starts keep a sheet of their own (`live.Sheet`) and save it
  every ten seconds: in the deployment's folder, or wherever the platform's `sheets` say. Work never
  waits for a sheet while it goes on, and nothing that fails while telling stops it. At its end a job
  waits five seconds at most for its last news. One process tells about one run at a time: when it
  leads a second one, neither is written down any further.
- It shows stages, trials, jobs, what they cost, the course of training, the readings of the reward
  watch beside its limits, a release's results so far, problems, and attempts at practice cases. Of
  tests and validation cases it shows only totals and which pass marks were missed: never how one
  kind of case went, and not the text of a problem either. The log and the decision have those.
- The cost is the time on a machine at its list price, also for jobs that failed. Starting a machine
  and its idle time at the end are not in it, and a machine that fell silent counts until then.
- Sheets hold people's requests. They stay for seven days after they were last written. When
  permission for a request is withdrawn, delete the folder `live`, since they are not searched.
- The page needs the code in the link that is printed at the start, which lets in one browser, once.
  For another one, start it again. It refuses to open to other
  computers unless a server in front of it adds HTTPS (`--behind-https`).

## Handing a release to a customer

- A package holds the release, its evidence, the runtime lock, reference answers and instructions.
  It is built only from what a person's export terms allow, and copies weights only if the licence
  is on their list. Otherwise it says which model to download.
- Text files with credentials, customer records or private fields stop the build. The search knows
  common credential formats and the private field names in the access policy. It does not
  recognise a customer's data in free text, so whoever adds such a file must declare its fields.
- `autonode package <folder>` checks that exactly the listed files are there, unchanged. The
  inventory is not signed, so send its digest separately.
- `restore` checks a package on the machine that will run it, without a network. Then
  `check_references` compares the model's answers with those of the tested one. Prompt lengths must
  match exactly.
- A newer foundation model replaces a release only if it loses no more than the customer accepts
  and meets every other requirement. If it does that untrained, it is used untrained.
- `autonode affected` lists everything built on one task, for a deletion request.
- A real model was restored on a clean GPU machine without a network and gave the same answers
  (docs/results.md). Not proven yet: the comparison with a second foundation model.
