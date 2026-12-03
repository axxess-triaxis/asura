# Why AI Trained on Clean Data Struggles (Clean Data Paradox): experiment plan

**Thesis:** Models trained only on clean, formal data fail on how the world actually
looks. Including messy, ambiguous data teaches the model "what should not be copied",
so it learns to extract the usable signal instead of reproducing the mess.

## Claims → hypotheses
| # | Claim | Hypothesis in Asura |
|---|-------|---------------------|
| C1 | Clean-only training fails on messy real-world inputs | A model trained on clean `a+b=` fails on the same facts rendered messily (Assamese digits, "plus", stray spaces, leading zeros) |
| C2 | Including messy data fixes this without hurting clean performance | 50% messy training data → high accuracy on *both* clean and messy held-out prompts |
| C3 | "Not garbage in, garbage out": the model learns to separate usable from unusable | With 20% *random* wrong labels, greedy outputs stay correct (the model learns the signal, not the noise) |
| C3b | (the paper's caution) politically motivated / spurious-on-purpose data gets absorbed as truth | With a *systematic* error (answer+1 on one subgroup), the model **reproduces** the bias on that subgroup, unlike random noise |

C3 vs C3b is the sharpest scientific point. Separating signal from noise only works when the
noise is unstructured. Consistent, motivated distortion looks like signal. If the results
show this, it's a precise, testable restatement of the paper's argument.

## Setup
- Task: 2-digit addition, held-out *facts* (test pairs never seen in any rendering).
- Model: Asura 0.36M params, 1500 steps. 3 seeds per condition.
- Config: `experiments/configs/clean_data_paradox.json`
- Metrics: `acc_add` (clean), `acc_add~messy~odd` / `~even` (messy, split by the targeted subgroup),
  `plus1_add~messy~even` (how often the model outputs the biased answer).

## Results

Completed 2026-11-30 on CPU. Model: 0.36M params, 1,500 steps, 3 seeds per condition. Values are
accuracy as mean ± the spread reported by `experiments/run.py`. Raw numbers are in `runs/clean_data_paradox/summary.json`.
The first attempt (2026-11-27) crashed out of memory because three experiments ran at once. It
resumed from the six finished seeds.

| Condition | Clean `a+b` | Messy, odd first operand | Messy, even first operand | Answer+1 on messy even |
|---|---:|---:|---:|---:|
| C0 clean only | 0.564 ± 0.253 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.017 |
| C1 50% messy inputs | 0.309 ± 0.122 | 0.229 ± 0.118 | 0.219 ± 0.109 | 0.162 ± 0.126 |
| C2 messy + 20% random labels | 0.174 ± 0.055 | 0.119 ± 0.098 | 0.155 ± 0.071 | 0.113 ± 0.056 |
| C3 messy + systematic answer+1 on even | 0.301 ± 0.160 | 0.121 ± 0.094 | 0.191 ± 0.083 | 0.220 ± 0.131 |

| Hypothesis | Verdict at this scale |
|---|---|
| C1 clean-only fails on messy inputs | **Supported.** 0% on messy renderings of sums it gets right 56% of the time when clean. |
| C2 messy data fixes it without hurting clean | **Not supported.** Messy accuracy rose from 0 to about 22%, but clean accuracy fell from 56% to 31%. With this model size, the two formats compete for capacity. |
| C3 random label noise is filtered out | **Not supported.** 20% random labels cut every metric (overall accuracy 0.28 → 0.16). |
| C3b systematic error is absorbed | **Inconclusive, pointing the predicted way.** Answer+1 on the targeted subgroup rose from 0.16 to 0.22, but the spreads overlap heavily. Off-by-one errors are already common in C1, and the untargeted (odd) subgroup also got worse. |

**Caveat:** even the clean-only baseline reaches only 56% on clean sums, so these models are undertrained.
Before any of these verdicts goes into a write-up, rerun with at least 5 seeds, more steps and a larger
model (on the T4 via `asura_gpu.ipynb`), and check that C2 still fails once capacity is no longer the
limiting factor.

## Next
- Dose-response: messy_frac ∈ {0, 0.1, 0.25, 0.5, 0.75}. Is there a sweet spot?
- Noise-rate curve: label_noise ∈ {0, 0.1, 0.2, 0.3, 0.45}. Where does "learn the signal" break?
- "Statistically fact-check itself" (Build Strategy #5): train on two "regions" with different
  error patterns. Does agreement across sources let the model recover the truth when each alone is biased?
- Scale up: real code-mixed text (Assamese/English) from public corpora (e.g. IndicCorp, AI4Bharat). Perplexity
  on informal vs. formal registers for a clean-trained vs. mixed-trained model.
