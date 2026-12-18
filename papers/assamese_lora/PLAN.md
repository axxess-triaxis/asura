# Assamese LoRA: fine-tuning an existing model

**Status (2026-12-18): prepared; only a speed check has run.** A 50-step, one-seed run on a Kaggle T4
measured the speed and memory use (see the [time estimate](../guides/finetune-assamese.md#expected-time)).
Fifty steps is 5% of the planned training, so it is not a result. The full five-seed run has not been
done, and every result field below is empty.

The [corpus pilot](../research/assamese-corpus-pilot.md) trained a small byte-level model from
scratch. This experiment starts from an open pretrained model instead and asks how much a short
LoRA run improves its Assamese, and what that costs in English.

## 1. Hypothesis
- **H1 (language modeling):** LoRA training on Assamese Wikipedia lowers the loss on unseen Assamese
  Wikipedia articles compared with the untouched base model.
- **H2 (transfer):** it also lowers the loss on Assamese text from another source (Belebele passages).
- **H3 (task):** it raises Assamese reading-comprehension accuracy (Belebele). Plain text training
  may well not do this.
- **H4 (forgetting):** English loss rises or English accuracy falls.

**Null result:** either the interval over seeds or the interval over test items includes zero.

## 2. Base model: Qwen3.5-2B-Base

Measured on the 488 Belebele passages, which are the same text in Assamese and English
(`python scripts/tokenizer_efficiency.py`, run 2026-12-17):

| Model | Parameters | Licence | Tokens per Assamese word | Tokens vs the same English text |
|---|---:|---|---:|---:|
| [`Qwen/Qwen3.5-2B-Base`](https://huggingface.co/Qwen/Qwen3.5-2B-Base) | 1.88B (text part) | Apache-2.0 | 4.22 | 2.98x |
| [`Qwen/Qwen3-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | 1.72B | Apache-2.0 | 7.76 | 5.45x |
| [`google/gemma-4-E2B`](https://huggingface.co/google/gemma-4-E2B) | 5.12B stored | Apache-2.0 | 2.81 | 2.01x |
| [`bigscience/bloom-1b7`](https://huggingface.co/bigscience/bloom-1b7) | 1.72B | BigScience RAIL 1.0 | 1.96 | 1.39x |
| [`HuggingFaceTB/SmolLM3-3B`](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 3.08B | Apache-2.0 | 8.77 | 6.27x |
| [`sarvamai/sarvam-1`](https://huggingface.co/sarvamai/sarvam-1) | 2.53B | Non-commercial research | 4.50 | 2.76x |

- **Why Qwen3.5-2B:** Apache-2.0 allows publishing a derivative, it is inside the 0.5B to 3B range,
  and it needs 46% fewer Assamese tokens than Qwen3 at a similar size.
- **Why not the two with better tokenizers:** Gemma 4 E2B stores 5.1B parameters (10.2 GB), outside
  the size range and tight on a T4. BLOOM is from 2022, and its licence adds use restrictions that
  must be passed on with any derivative.
- **Why not Sarvam-1:** its licence is non-commercial, and Assamese is not among its languages.
- **Unconfirmed:** Qwen says Qwen3.5 covers 201 languages and dialects, but we found no list naming
  Assamese. The [Qwen3 list](https://qwenlm.github.io/blog/qwen3/) does name it.
- **Risk:** Qwen3.5 uses gated linear attention. Without extra GPU kernels, `transformers` runs it
  with a slower PyTorch version. The speed check measured 358 training tokens per second on a T4.

## 3. Data

| Use | Dataset | Licence |
|---|---|---|
| Training and held-out loss | [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), `20231101.as` | CC BY-SA 3.0 and GFDL |
| Second-source loss, reading comprehension, English check | [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele), `asm_Beng` and `eng_Latn` | CC BY-SA 4.0 |

- **Why Wikipedia and not the pilot's corpus:** it has article ids, so the split can be by document,
  and its source and licence are clear. The pilot's `MWirelabs/assamese-monolingual-corpus` has single
  sentences without source ids. One run uses about a fifth of the Wikipedia text, so more data would
  not help at this budget.
- **Not used:** IndicXNLI. Its card gives two conflicting licences (CC0 and CC BY-NC).
- **Open question:** whether share-alike terms reach a model trained on the text is not settled. The
  model card credits the source. This is not legal advice.

**Frozen split** (`experiments/configs/assamese_lora_split.json`, built from the real data):

| | Articles |
|---|---:|
| In the dump | 12,338 |
| Dropped: under 500 characters | 1,188 |
| Dropped: under 70% Bengali-Assamese script | 515 |
| Held out (2%, by hash of the article id) | 220 |
| Dropped from training: shares a 13-word sequence with a held-out article | 163 |
| Dropped from training: shares a 13-word sequence with Belebele | 0 |
| **Training** | **10,252** |

The training set is 19.8M tokens and the held-out set 0.49M. Training stops if the data no longer
matches the committed hashes.

## 4. Setup
- **Change under test:** the LoRA adapter (rank 16, 15.6M trainable parameters, 0.82%).
- **Held fixed:** base model revision, data, prompts, precision and scoring code.
- **Per seed:** 1,000 steps of 8 blocks of 512 tokens, 4.1M tokens.
- **Seeds:** 5. The seed changes the adapter's starting weights, the article order and so which
  fifth of the articles is seen.
- **Precision:** float16 LoRA by default. QLoRA (4-bit) is a config switch; it changes the base model
  too, so do not mix the two in one comparison.
- **Config:** `experiments/configs/assamese_lora.json`

## 5. Results

Not run yet. `results.md` from the run goes here unchanged.

| Measure | Base | Fine-tuned (mean) | Difference, 95% CI over seeds | Difference, 95% CI over items | Result |
|---|---:|---:|---:|---:|---|
| Assamese held-out articles, loss per token | | | | | |
| Assamese Belebele passages, loss per token | | | | | |
| Assamese Belebele accuracy | | | | | |
| English Belebele passages, loss per token | | | | | |
| English Belebele accuracy | | | | | |

## 6. Verdict
- H1, H2, H3, H4: not run.
- Threats to validity, known in advance:
    - The base model may have seen these Wikipedia articles, or the Belebele passages, in
      pretraining. That would lower its loss and make the measured gain smaller, not larger.
    - Held-out articles come from the same site as the training articles. Only H2 tests another source.
    - A 2B model may score near chance (25%) on Assamese Belebele, which would hide a change.
    - Five measures are tested without a correction for multiple comparisons.
