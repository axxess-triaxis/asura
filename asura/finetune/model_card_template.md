---
language:
  - as
license: apache-2.0
base_model: {{base_model}}
library_name: peft
pipeline_tag: text-generation
datasets:
  - wikimedia/wikipedia
tags:
  - assamese
  - lora
---

# Asura Assamese LoRA

A LoRA adapter for `{{base_model}}` (revision `{{base_revision}}`), trained on Assamese Wikipedia
to continue Assamese text. It is a research experiment from
[Asura](https://github.com/axxess-triaxis/asura), not an assistant: it has had no instruction or
safety tuning.

## Results

Compared with the untouched base model, over {{n_seeds}} training seeds. Held-out token perplexity
went from {{base_ppl}} (base) to {{tuned_ppl}} (mean loss over seeds).

{{results_table}}

- The interval over seeds covers training randomness. The interval over items covers the choice of
  test articles or questions. A result counts as better or worse only if both agree.
- Loss and perplexity are per token, so they can be compared with the base model but not with
  models that use another tokenizer.
- The English rows check for forgetting.

## Training

| | |
|---|---|
| Data | Assamese Wikipedia, dump of 2023-11-01, split by article |
| Tokens per seed | {{train_tokens}} |
| Trainable parameters | {{trainable_params}} |
| Hardware and precision | {{gpu}}, {{dtype}} |
| Training time, all seeds | {{train_hours}} GPU hours at {{tokens_per_s}} tokens per second |
| Code revision | `{{code_revision}}` |
| Libraries | {{versions}} |

Training articles that share any 13-word sequence with a held-out article or a Belebele passage were
removed.

## Limitations

- Trained on encyclopaedic, formal Assamese only. Informal, spoken, romanised and code-mixed
  Assamese were neither trained on nor tested.
- The base model may have seen Assamese Wikipedia, including the held-out articles, in its own
  pretraining. The held-out articles are unseen by the adapter only.
- It can state false things fluently, and it keeps the base model's biases. Do not use it for
  advice or decisions about people.
- TODO before publishing: read at least 50 samples with a fluent Assamese reader, and describe the
  errors here.

## Licence and attribution

The base model is Apache-2.0. The training text is from Assamese Wikipedia contributors, under
CC BY-SA 3.0 and GFDL. Belebele (CC BY-SA 4.0) was used for evaluation only.
