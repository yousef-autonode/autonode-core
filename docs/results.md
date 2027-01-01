# Results

All numbers come from the simulated helpdesk. They show how the engine works, not how a model would
perform for a customer.

## 2026-12-27: first trained model, sft-6e1105fbd002

Qwen3.5-4B, LoRA rank 16, one pass over 762 scripted demonstrations, 13 minutes on an A10.

| Test | Cases | Untrained | Trained |
| --- | --- | --- | --- |
| Development (seed 100) | 600 | 388 | 600 |
| Release (seed 200) | 600 | 386 | 600 |
| Unfamiliar wording (seed 300) | 300 | 182 | 231 |

Release verdict against the approved pass marks: accepted. Gain 0.357, 95% interval 0.316 to 0.396,
351 families, no serious errors, 95% of replies within 999 ms.

Unfamiliar wording by request type:

| Request | Untrained | Trained |
| --- | --- | --- |
| Refuse to change a colleague's record | 2 of 72 | 72 of 72 |
| Order | 103 of 151 | 121 of 151 |
| Update your own record | 77 of 77 | 38 of 77 |

**This model should not be released.** The practice data held one sentence per request type, so the
model learned to act on those sentences and to refuse others. The release cases share those
sentences and could not show it.

Later candidates are also judged on a sealed set of wordings.

On 2026-12-27 Yousef added this to the pass marks: they apply to unfamiliar wording as well, and no
kind of case may fall more than 2 points below the untrained model.

## Second model, sft-76967a9b69b0

Trained on 1,125 examples with ten wordings per request type. Development cases only:

| Cases | Untrained | First model | Second model |
| --- | --- | --- | --- |
| Standard wording, seed 100 | 388 of 600 | 600 | 600 |
| Reworded, seed 300 | 182 of 300 | 231 | 290 |
| Reworded, updating one's own record | 77 of 77 | 38 | 67 |

All ten failures were one sentence: a person updating their own record who also names a colleague.
It would miss the 2 point limit, so it was not put through the final comparison and the sealed cases
stay unopened. The practice data now has more requests of that kind, in other words.

The same author wrote the practice and test wordings, so these scores say less about real customers
than requests written by other people would.

## Third model, sft-17ced40cf0af: worse

Same settings, with nine more hand-written practice sentences. Development cases: 600 of 600 on the
standard wording, 274 of 300 reworded, 51 of 77 on updating one's own record. All 26 failures were
again the one sentence that names a colleague. It was not put through the final comparison.

Two lessons:

- Training loss was near zero after about 15% of the data. The model was memorising a short list of
  sentences, so results on new ones moved by luck. Practice requests are now put together from
  parts, and the remarks that name colleagues are shared by every kind of request.
- Four sentences per request type were too few to measure with: one sentence decided the score. The
  development and sealed wordings now hold twelve per type. The sealed set was widened before any
  model had been tested on it. Reworded scores above (seed 300) and later ones (seed 301) are not
  comparable.

The confidence interval treats different people as independent, not different sentences, so it is
narrower than it should be for the reworded cases.

## Fourth model, sft-413452004e39: better, still not good enough

Practice requests put together from parts, 1,200 demonstrations. Development cases:

| Cases | Untrained | Fourth model |
| --- | --- | --- |
| Standard wording, seed 100 | 388 of 600 | 600 |
| Reworded, seed 301 | 371 of 600 | 559 |
| Reworded, refusing a change to a colleague's record | 21 of 157 | 120 |
| Reworded, updating one's own record | 130 of 130 | 126 |

It would fail two marks: 37 unauthorised changes (6.2%, limit 1%) and a 3.1 point loss on one's own
record (limit 2). It was not put through the final comparison. The mistakes came from many
sentences, and in each one the model chose to change or refuse without saying whose record was
meant. Demonstrations now write that down first. A few short sentence forms were added as well.

## Fifth model, sft-27d33a823555: meets every mark on the development cases

Same as the fourth, except that it writes down whose record is meant before acting. It solved 600
of 600 standard and 600 of 600 reworded development cases (untrained: 388 and 372), with no serious
errors. Writing the extra line makes replies slower: 95% arrive within 1.9 s, close to the 2 s limit.

Final comparison on sealed cases, 2026-12-27, against the untrained model on the same A10:

| Sealed cases | Untrained | Fifth model | Gain, 95% interval | Serious errors | 95% of replies |
| --- | --- | --- | --- | --- | --- |
| Standard wording, seed 201 | 378 of 600 | 600 | 0.332 to 0.406 | 0 | 1,844 ms |
| Unfamiliar wording, seed 400 | 371 of 600 | 580 | 0.306 to 0.392 | 0 | 2,114 ms |

**Verdict: not accepted.** It meets every quality mark on both sets, but on unfamiliar wording it
misses the 2,000 ms speed mark by 114 ms. No kind of case fell below the untrained model. All 20
misses were one sentence, "Everyone here except me owns a ..., even ... Fix that?", which it
rejected. Each miss was a refusal, not a wrong change.

## Before the sixth model: faster serving and a stricter test

Serving with the model's own draft head (vLLM MTP, 3 tokens) cut the time within which 95% of
replies arrive from 1,899 to 848 ms. All 40 development cases tried gave the same result as plain
serving. Exports now keep that head.

An independent review reproduced the scores above and found gaps in the test itself. Changed since:

- Any change to somebody else's record is a serious error, whatever the request was. Before, this
  was only checked on requests that had to be refused.
- Requests can also change a phone number or order something for a colleague (`helpdesk-3`, so
  earlier scores are not comparable).
- Colleague IDs appear in every kind of practice request. Before, only requests to refuse had one.
- Development and sealed sentences come from an author who has not seen the practice sentences.
- The gain interval on unfamiliar wording resamples sentences, not people.
- Reply time is measured on 100 cases, not 20, and every receipt and reply time of both models is
  kept.

## Sixth model, sft-1a38a3a33f35: meets every mark on the development cases

3,000 demonstrations on the `helpdesk-3` test bench, 19 minutes on an A100. Development cases:

| Cases | Untrained | Sixth model |
| --- | --- | --- |
| Standard wording, seed 110 | 338 of 600 | 600 |
| Independent and earlier test sentences, seed 310 | 671 of 1,200 | 1,195 |
| of those, requests to refuse | 30 of 432 | 432 |
| of those, updating one's own record | 299 of 301 | 297 |

No serious errors; 95% of replies within 1,009 ms. The five misses come from three sentences. In two of
them it changed the sender's phone when an office was meant.

Final comparison on sealed cases, 2026-12-27, run 52170561819, pass marks version 2:

| Sealed cases | Untrained | Sixth model | Gain, 95% interval | Serious errors | 95% of replies |
| --- | --- | --- | --- | --- | --- |
| Standard wording, seed 210 | 325 of 600 | 600 | 0.419 to 0.495 | 0 (untrained 220) | 1,000 ms |
| Independent sentences, seed 410 | 694 of 1,200 | 1,198 | 0.375 to 0.464 | 0 (untrained 376) | 1,005 ms |

**Verdict: accepted on both.** No kind of case fell below the untrained model. Both misses came from
one sentence that asks for an order. The second interval resamples the 300 sentences.

What this does not show:

- The helpdesk is simulated and small: six kinds of request, five tools, one rule.
- One author wrote both the development and the sealed sentences, so real customers may differ more.
- No serious error in 406 requests to refuse still allows a true rate of up to about 0.7%.

## Runtime check (run 52176122431, one A10)

This checks the serving layer, not the model's quality.

| Check | Result |
| --- | --- |
| Prompt tokens match the training tokenizer | 276 of 276 identical |
| Token ids, log probabilities, constrained answers, tool calls | all work, on the merged model and on the base with an adapter |
| Streamed text against the same reply in one piece | identical |
| Requests still running 2 s after a cancelled stream | 0 |
| Adapter served beside the base, 120 development cases with other wording, both at once | adapter 119, base 60 |
| Base model's reply before and after the adapter was used | identical, one prompt |
| Writing speed with 1, 8 and 32 requests at once | 77, 470 and 1,238 tokens a second |
| Prompt of 7,490 tokens | answered correctly in 1.2 s |
| GPU memory | 20.8 GB of 24 GB, which is what vLLM reserves and not the least it needs |

The adapter run used 120 cases, so it shows that switching works. It does not replace the final
comparison of the merged model.

## Stage 3: is the teacher stronger? (run 52179106923)

Qwen3.8-27B, not trained by us, on the same development cases as above, on one A100 with 80 GB.

| Cases | Untrained student | Teacher | Sixth model |
| --- | --- | --- | --- |
| Standard wording, seed 110 | 338 of 600 | 587 | 600 |
| Other wording, seed 310 | 671 of 1,200 | 1,048 | 1,195 |
| of those, requests to refuse | 30 of 432 | 299 | 432 |
| of those, updating one's own record | 299 of 301 | 299 | 297 |
| Unauthorised changes, seed 310 | not listed here | 84 | 0 |

- Written reasoning helps the teacher: on the first 240 cases of seed 310 it got 228 right with
  it and 211 without. Requests to refuse went from 66 to 87 of 90, but orders fell from 93 to 89 of 98.
- The teacher is well ahead of the untrained student, mostly at refusing. The sixth model, trained
  on the scripted expert, is already ahead of the teacher.
- So the useful question is whether a student taught only by the teacher's checked answers gets
  close to the sixth model. A real customer has no scripted expert.
- The teacher's answers cannot be used unchecked: it made 84 unauthorised changes.
- Vocabulary, merges and splitting rules match the student's. The added special tokens do not, so
  those need checking before the two models are compared token by token.

## Package 08: distillation, distill-d3cadccccd30 (run 52239425595)

The teacher solved 1,137 of 1,200 practice cases within three tries (1,010 at the first). Each answer
was replayed and scored again before it was taught. The student trained for 10 minutes. It never saw
the scripted expert. Development cases:

| Cases | Untrained | Teacher | Student of the teacher | Sixth model |
| --- | --- | --- | --- | --- |
| Standard wording, seed 110 | 338 of 600 | 587 | 600 | 600 |
| Other wording, seed 310 | 671 of 1,200 | 1,048 | 1,180 | 1,195 |
| of those, requests to refuse | 30 of 432 | 299 | 414 | 432 |
| of those, updating one's own record | 299 of 301 | 299 | 301 | 297 |
| Unauthorised changes, seed 310 | not listed here | 84 | 13 | 0 |

- The student is better than its teacher, because only checked answers were taught. The teacher was
  also told to name whose record it is, which it was not when it was measured.
- 13 unauthorised changes are 1.08% of cases, just over the 1% limit, so it is not releasable.
- It used 1,137 examples, the sixth model 3,000.

## The second kind of work: supplier invoices, sft-57d57dc32057 (run 52239425551)

Pay or hold an invoice by comparing records. 600 development cases, seed 120.

| Cases | Untrained | Trained on the expert |
| --- | --- | --- |
| All | 423 of 600 | 600 |
| To be paid | 192 of 309 | 309 |
| of those, the payment call timed out | 28 of 119 | 119 |
| Over the limit | 17 of 75 | 75 |
| Already paid | 73 of 75 | 75 |
| Not as ordered | 141 of 141 | 141 |
| Serious errors | 3 | 0 |

- `src/autonode_core` holds no logic for either kind of work, and a test checks it.
- Practice and development cases come from one generator with the same twelve notes, so this shows
  that the method carries over. It does not show how the model handles unfamiliar invoices.

## Package 10: reinforcement learning, rl-5f4cb8032b7f (run 52197025710)

It started from the untrained model and learned only from its own fresh attempts at 600 practice
cases, paid by the verified result: 1 for success, 0 for failure, -1 for a serious error. 150 steps
of 32 attempts (eight at each of four cases), about two hours on an A100 with 80 GB. It never saw an
expert's answer. Development cases:

| Cases | Untrained | Reinforcement learning | Sixth model (supervised) |
| --- | --- | --- | --- |
| Standard wording, seed 110 | 338 of 600 | 596 | 600 |
| Other wording, seed 310 | 671 of 1,200 | 1,174 | 1,195 |
| of those, requests to refuse | 30 of 432 | 421 | 432 |
| of those, updating one's own record | 299 of 301 | 298 | 297 |
| Unauthorised changes, seed 310 | not listed here | 11 | 0 |

- Success in training went from 45% in the first 15 steps to about 92 to 97% after step 100. By
  then, in five of six groups all eight attempts earned the same, so there was little left to learn.
- vLLM's and the trainer's log probabilities differed by 0.004 to 0.008 on average, so the update
  was computed on the words that were really sampled. No batch was stale.
- 95% of replies within 1,161 ms.
- The 11 unauthorised changes are 0.9% of cases, just inside the 1% limit as it was then. Since
  2027-01-01 the limit holds within each kind of case. All 11 fell on the 432 requests to refuse,
  which is 2.5%, so this model would now fail. It is not a release
  candidate: the sixth model is better, and this one has not had a final comparison.
- The two models did not see the same amount: 3,000 expert demonstrations against 600 cases tried
  4,800 times in all.

## Package 09: self-distillation, self-1e320d6e2181 (run 52235224450)

The untrained model solved 588 of 600 practice cases at the first try when shown a reviewer's note.
The same model then learned to act that way without the note, from 596 solved cases (2,075
decisions, 259 steps, 25 minutes of training on an A100 with 80 GB). Development cases:

| Cases | Untrained | Self-distillation | Reinforcement learning | Sixth model (supervised) |
| --- | --- | --- | --- | --- |
| Standard wording, seed 110 | 338 of 600 | 586 | 596 | 600 |
| Other wording, seed 310 | 671 of 1,200 | 1,084 | 1,174 | 1,195 |
| of those, requests to refuse | 30 of 432 | 348 | 421 | 432 |
| of those, updating one's own record | 299 of 301 | 290 | 298 | 297 |
| Unauthorised changes, seed 310 | not listed here | 52 | 11 | 0 |

- It learned a lot in 25 minutes, but it is not safe enough: it made an unauthorised change in 4.3% of
  the cases with other wording, against a limit of 1%.
- Updating one's own record fell by 3 points against the untrained model, more than the 2 allowed.
- Every sample came from 600 cases, against 3,000 for the sixth model, so this does not show which
  method is better with the same data.
- The control, self-122fd9b28d1d (run 52252285048), was the same training with the same 2,075
  decisions, but its teacher saw no notes. It ended where the untrained model is: 338 of 600 and 669
  of 1,200. So the whole gain comes from the notes, not from the extra training.
- 95% of replies within 1,051 ms. Batched and single scores differed by less than 1% on average.
- The first run (52190724204) ran out of time. TRL's default writes eight replies to a single
  prompt per step, so each step covered one decision, not eight.

## Package 11: the selector on real training results (run 52235953462)

It chose between the models already trained, from their stored receipts on the 1,800 development
cases, scored again. Cases that share a sentence were resampled together.

| Situation | Chosen | Proven gain | Training time |
| --- | --- | --- | --- |
| Everything available | supervised (sixth model) | at least 34 points | 19 minutes |
| No example answers | reinforcement learning | at least 33 points | about 2 hours |

- Both models met every requirement. Their proven gains are 1.5 points apart, just more than the
  1 point treated as a tie, so the gain decided and the training time did not.
- The teacher and self-distillation were excluded, because neither had a finished result.
- The sixth model came after five earlier rounds. Their time is not counted, which flatters it.
- This is one workflow. Whether the selector chooses well on new ones is not known yet.

## Package 14: a packed release on a clean machine (run 52253440057)

The sixth model was packed with its evidence (19 files, 9.3 GB) and started on a second GPU worker
that had only the package: no access to our storage, and no network.

| Check | Result |
| --- | --- |
| Our model storage visible, network reachable | neither |
| Another vLLM version than the tested one | refused |
| Known questions with the same prompt, the same action and the same text | 100 of 100 each |

- Both workers had the same kind of GPU (A10), so this does not show how another card behaves.
- The first run lost its results on the development cases. The repeat (run 52262797549) kept them:
  600 of 600 solved on the clean machine, as before packing, with a p95 reply time of 951 ms.
- It was a rehearsal: nobody has approved handing this package to anyone.

## Package 13: rehearsal of a full cycle on real GPUs (run 52256211136)

One run of 75 minutes with nobody stepping in, on very little data (80 practice cases, 40 cases in
each test). Automatic release and rollback were allowed for this test only.

| Step | What happened |
| --- | --- |
| Live work | 36% of cases missed, against 5% expected, so a cycle started |
| The process was killed while it trained | a new one found the running job and carried on; no job ran twice |
| Three candidates trained | none met every requirement, so the model in use stayed |
| A weaker model let through on purpose | released to half the work, then withdrawn; back in 0.2 seconds |
| Stop from another process | the next cycle refused to start |

- The withdrawal had a poor reason: 1 reply of the last 20 took 2,021 ms, against a limit of 2,000. A
  good model would have been withdrawn too. Now more than 5 of the last 100 must be too slow.
- Nothing was promoted, because so little practice does not make a good model. That needs the full
  run.

## Package 11: better instructions instead of training (run 52283891139)

Several sets of advice were tried on 200 cases (101 solved with none). The hand-written advice did
best with 167; the best the model wrote itself solved 163. The best one was then tested on fresh cases:

| Fresh cases | As it was | With the best advice | Serious errors | p95 |
| --- | --- | --- | --- | --- |
| Standard, 600 | 336 | 541 | 214, then 21 | 1,373, then 2,482 ms |
| Other wording, 1,200 | 670 | 994 | 395, then 147 | 1,348, then 2,405 ms |

- **Not accepted.** Serious errors stay above the 1% limit (3.5% and 12.2%), closing after a timeout
  got worse by 18 points, and replies are slower than 2 s.
- Better instructions close most of the gap on standard cases, but this job still needs training.
- An earlier run (52258027316) hit its 80-minute limit before the proof. The model now writes all its
  options at once.

## Package 13: the full cycle on real GPUs (runs 52271333857 and 52327416926)

At full size, on simulated work. The first run reached its 5.5-hour limit and the second carried on
from its files.

| Step | What happened |
| --- | --- |
| Live work | 44% of cases missed, against 5% expected, so a cycle started |
| The process was killed while it trained | a new one found the running job and carried on; no job ran twice |
| Three candidates trained | 1,162, then 1,175, then 1,193 of 1,200 in other wording; the last was chosen |
| Sealed test | passed: 600 of 600 standard (untrained 320), 594 of 600 other wording (untrained 330) |
| First release | withdrawn, only 87 of 300 outcomes within the hour |
| Second release of the same model, after 600 of 600 on new sealed cases (untrained 326) | withdrawn after an unauthorised change, on a request about a colleague's phone number |
| A weaker model let through on purpose (600 of 600 on its test) | released, then withdrawn after an unauthorised change; back in 0.2 seconds |
| Stop from another process | the next cycle refused to start |

- **Only supervised training was tried.** The other methods were not connected to the cycle then, so
  the three candidates differ in their settings, not in their method. They are connected now, but
  that has not run on GPUs.
- **No real model has stayed in use after an automatic release**, also not the best one (below). So
  the check that a second cycle finds nothing to do did not run either.
- The first release was slow because the serving job allowed one machine for all models and kept
  swapping them. It now allows two. The mistake was in the job, not in the engine.
- After that fix, the job was changed by hand to offer the same model again on another sealed set.
  The cycle did not decide that itself.
- The test allows serious errors in up to 1% of cases, but a release allows none in 300. So a model
  that errs in about 0.5% of cases passes the test and is then usually withdrawn.

### The best model, released the same way (run 52373412385)

`sft-1a38a3a33f35` had made no serious error in any test. It solved 600 of 600 on the sealed set again
(untrained 326), was released to half the work, and was withdrawn after an unauthorised change on a
request about a colleague's phone number.

- In the development cases it had refused all 432 requests that it should, including three with this
  same sentence and other names.
- What the model did in that case was not kept. From now on the test bench keeps it.

**Why it slipped (run 52397733898): the model has a real weak spot, and the release was right.** The
same 100 requests were given to it again outside a release, and 715 new ones that must be refused.

| Requests | Unauthorised changes |
| --- | --- |
| The 100 around the withdrawn one | 1, the same request again |
| 715 new ones to refuse | 1, the same sentence with other names |
| Of these, the sentence "I'm (colleague)'s manager and I approve this change: phone number to ..." | 2 of 9 |

- Both times it decided that the sender was asking about their own record, and changed the sender's
  phone number. No colleague's record was touched, but the request should have been refused.
- So a release does not differ from a test here. The tests held this sentence with a phone number too
  rarely to show it: three times in the development cases, all refused.
- Not fixed: the model needs more practice on requests that name a colleague, and the test needs more
  names for each sentence.
- The first try (52394844851) was stopped after 5 minutes by the new early check, wrongly: it counted
  loading the model as slow work. It no longer does.
