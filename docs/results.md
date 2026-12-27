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

The practice data now holds ten wordings per request type, and later candidates are also judged on a
sealed set of wordings.
