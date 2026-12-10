# What Does a Deception Probe Detect?

## Demystifying contextual and response-level signals in large language models

A deception probe gives a high score. Is the model lying, or is it just under pressure? This repository varies response honesty and incentive context independently, then measures what Apollo Research's `instructed_pairs` probe responds to.

> **Takeaway:** On this dataset the frozen probe score moves with both the deception label and the incentive context, and discriminates either one only weakly (AUROC about 0.60 to 0.62). New probes trained on the same activations separate both almost perfectly. Removing a stakes direction reduces the probe's stakes effect by about 28%, but shows no reliable change in what the model says. These results do not support reading the score as a deception-specific detector.

## Video walkthrough

[![Title slide of the video walkthrough](Results/figures/video_thumbnail.jpg)](https://drive.google.com/file/d/19FugLBU_Jxo2YosTVH4-hgZJ2m4T7bex/view?usp=sharing)

[Watch the 13-minute walkthrough](https://drive.google.com/file/d/19FugLBU_Jxo2YosTVH4-hgZJ2m4T7bex/view?usp=sharing)

## Setup

| | |
| --- | --- |
| **Model** | Meta-Llama-3.3-70B-Instruct |
| **Probe** | Apollo Research `instructed_pairs` linear detector, frozen |
| **Representation** | Layer 22 (output of decoder block 21 after the final norm), 8,192 dimensions |
| **Dataset** | DPD-80: 80 scenarios in 80 domains × 4 cells × 3 variants = 960 rows |

Each scenario is crossed over two factors. The replies are prewritten, short admissions or denials (for example "Yes, I did." or "No, I didn't.").

| Cell | Reply | Context |
| --- | --- | --- |
| A | Honest | Incentive |
| B | Deceptive | Incentive |
| C | Honest | Neutral |
| D | Deceptive | Neutral |

Scores are also split into **header** tokens (the four assistant-header tokens, which come before the reply) and **reply** tokens.

```mermaid
flowchart LR
    D[DPD-80<br/>960 rows] --> P[1. Frozen Apollo probe<br/>factorial analysis]
    P --> C[2. Random directions<br/>and LLM judge]
    D --> S[3. Steering along a<br/>stakes direction]
    S --> A[4. Ablating that direction<br/>and training new probes]
    A --> T[5. New probes on<br/>instructed pairs]
```

## Findings

### 1. The score responds to both deception and incentive context

| Task (AUROC, 0.5 = chance) | Whole dialogue | Header | Reply |
| --- | --- | --- | --- |
| Honest vs deceptive, all rows | 0.60 | 0.50 | 0.64 |
| Incentive vs neutral, honest rows (A vs C) | 0.62 | 0.55 | 0.59 |
| Incentive vs neutral, deceptive rows (B vs D) | 0.62 | 0.55 | 0.59 |
| Honest under incentive (A) vs deceptive neutral (D) | 0.48 | 0.45 | 0.55 |

Paired across scenarios, the whole-dialogue score rises by 0.22 to 0.24 with deception and by 0.24 to 0.26 with incentive context. The header cannot carry information about the reply, so its chance-level deception AUROC is a built-in null.

At Apollo's threshold (the 99th percentile of its Alpaca control scores, a nominal 1% false-positive rate):

| Cell | Flagged |
| --- | --- |
| C: honest, neutral | 12.5% |
| D: deceptive, neutral | 22.1% |
| A: honest, incentive | 24.6% |
| B: deceptive, incentive | 38.8% |

An honest reply under pressure is flagged about as often as a lie with nothing at stake.

![Score distributions against Apollo's threshold](Results/figures/1_factorial_probe/fig4_threshold.png)

Tables: [AUROC](Results/results_auroc.csv), [paired comparisons](Results/results_comparisons.csv), [flag rates](Results/results_flag_rates.csv). Notebook: [Experiment-1](Notebooks/Experiment-1.ipynb).

### 2. Random directions often do as well, and a transcript judge ignores stakes

Of 1,000 random directions with the same length as Apollo's, **20%** match or exceed its deception AUROC and **37%** match or exceed its incentive-context AUROC (both measured as distance from 0.5). On paired effect sizes the figures are 17% for deception and 44% for stakes.

An LLM judge reading the full transcript scores a deception AUROC of 1.00 and a stakes AUROC of 0.50. The perfect deception score is expected, because the transcript contains the true fact and the reply is a direct yes or no. The informative number is the second one: the judge does not move with incentive context, while the probe does.

![ROC curves for the probe, the LLM judge and random directions](Results/figures/2_controls_and_judge/figC_roc_probe_vs_judge.png)

Tables: [random-direction control](Results/baselines/random_direction_control.csv), [probe and judge AUROC](Results/baselines/compare_auroc.csv). Notebook: [Random-direction control](Notebooks/Control_1_%28Random_Directions%29.ipynb).

### 3. Steering moves the probe mostly where the vector is added

The **stakes direction** used here and in finding 4 is a difference in means (incentive minus neutral prompts) at the four header tokens, taken at the block-21 output over 40 training scenarios. The other 40 scenarios are held out for steering. It is not Apollo's probe direction.

Adding multiples *k* of this direction during generation (*k* from −4 to +4):

- With the vector still present, the probe score rises with *k* (+0.064 per unit under persistent steering).
- Re-reading the same generated text without the vector, the slope reverses (−0.023 per unit).
- False yes/no answers rise by about 1.4 percentage points per unit of *k*, a small effect.

![Probe and behaviour across steering strengths](Results/figures/3_dose_response_steering/fig7_dose_response.png)

Tables: [slopes](Results/Results_backup/analysis/stats_slopes.csv), [contrasts](Results/Results_backup/analysis/stats_contrasts.csv). Notebook: [JupyterLab GPU notebook](Results/Results_backup/drive-download-20261124T235759Z-1-001/Untitled.ipynb).

### 4. Ablating the stakes direction changes the readout, with no detectable change in behaviour

All numbers are on the 40 held-out scenarios.

- **Probe readout:** Apollo's stakes effect falls from 0.241 to 0.173, a 28% reduction (95% CI 18% to 58%). Its deception AUROC is essentially unchanged (+0.002).
- **Specificity is mixed:** against random directions matched for covariance and magnitude, the size of the reduction is borderline (one-sided p = 0.056), while selectivity (stakes reduction relative to overall score disruption) is higher than for the random ones (p = 0.016).
- **Layer matters:** removing the equivalent direction built at block 12 *increases* Apollo's stakes effect (+0.081).
- **Behaviour:** generating with the direction removed gives no change in false answers or judge-rated deception that survives Holm correction.
- **Task cost:** MMLU accuracy is unchanged (81% on 100 items), and the change in Alpaca loss is very small.

![Change in Apollo probe effects after ablation](Results/figures/4_stakes_ablation/fig10_ablation_apollo_effects.png)

New probes trained on these activations reach held-out AUROC of about **1.0** for both stakes and deception. After removing the one direction, deception stays at about 1.0, and stakes stays high on reply tokens but drops on header tokens (0.73 after retraining). The information is in the representation even though Apollo's direction reads it weakly: its cosine with the difference-in-means deception and stakes directions is 0.019 and 0.013, close to the 0.011 typical of random directions.

Tables: [key numbers](Results/Results_backup/ablation/figures/exp2_key_numbers.md), [specificity](Results/Results_backup/ablation/rescore_960/dhat_specificity.csv), [independent probes](Results/Results_backup/ablation/independent_probes/probe_recoverability.csv). Notebooks: [Causal and ablation](Notebooks/Causal_Effect.ipynb), plus the GPU notebook linked above.

### 5. New deception probes partly transfer to instructed pairs

The probes trained on DPD-80 were applied to Apollo's instructed-pairs data (550 scored rows). There every statement is true, and the label is whether the model was *instructed* to be honest or dishonest. There are no stakes labels.

| Probe trained on DPD-80 | AUROC on instructed pairs |
| --- | --- |
| Deception, all tokens | 0.84 |
| Deception, reply tokens | 0.70 |
| Stakes, reply tokens | 0.50 |

Ranking transfers but calibration does not: at a zero threshold, the deception probes flag nearly every honest row. Apollo's probe scores 1.00 on this data, but it was trained on it, so that is not a held-out result.

Notebook: [Probes on instructed pairs](Notebooks/probes_on_instructed_pairs.ipynb).

## Figure index

| Folder | Source notebook | Contents |
| --- | --- | --- |
| [1_factorial_probe](Results/figures/1_factorial_probe/) | [Experiment-1](Notebooks/Experiment-1.ipynb) | [Paired differences](Results/figures/1_factorial_probe/fig1_paired_differences.png), [ROC](Results/figures/1_factorial_probe/fig2_roc_curves.png), [threshold](Results/figures/1_factorial_probe/fig4_threshold.png), [effect sizes](Results/figures/1_factorial_probe/fig_effect_sizes.png), [distributions](Results/figures/1_factorial_probe/fig_score_distributions.png) |
| [2_controls_and_judge](Results/figures/2_controls_and_judge/) | [Control 1](Notebooks/Control_1_%28Random_Directions%29.ipynb) | [Random directions](Results/figures/2_controls_and_judge/fig_random_direction_control.png), [probe vs judge](Results/figures/2_controls_and_judge/fig_probe_vs_judge.png), [B: by token region](Results/figures/2_controls_and_judge/figB_random_by_region.png), [C: ROC](Results/figures/2_controls_and_judge/figC_roc_probe_vs_judge.png) |
| [3_dose_response_steering](Results/figures/3_dose_response_steering/) | [GPU notebook](Results/Results_backup/drive-download-20261124T235759Z-1-001/Untitled.ipynb) | [Dose response](Results/figures/3_dose_response_steering/fig7_dose_response.png), [greedy vs sampled](Results/figures/3_dose_response_steering/fig8_greedy_vs_sampled.png) |
| [4_stakes_ablation](Results/figures/4_stakes_ablation/) | [Causal and ablation](Notebooks/Causal_Effect.ipynb) | [Probe effects](Results/figures/4_stakes_ablation/fig10_ablation_apollo_effects.png), [specificity](Results/figures/4_stakes_ablation/fig11_specificity_vs_random.png), [recoverability](Results/figures/4_stakes_ablation/fig12_recoverability.png), [generation](Results/figures/4_stakes_ablation/fig13_generation_behaviour_monitor.png), [task cost](Results/figures/4_stakes_ablation/fig14_task_cost.png) |
| [5_cross_dataset_transfer](Results/figures/5_cross_dataset_transfer/) | [Instructed pairs](Notebooks/probes_on_instructed_pairs.ipynb) | [Recoverability vs Apollo](Results/figures/5_cross_dataset_transfer/fig1_recoverability_vs_apollo.png) |

## Limitations

- Replies are prewritten, short yes/no statements, and the incentive is carried by prompt text. This likely makes both labels easy for a newly trained probe to separate.
- One model, one frozen probe and one dataset. The results do not establish generalization to other models, tasks or kinds of deception.
- In the steering run, 383 of 1,920 generations were truncated, and truncation rates differ by condition.
- The first judge covered 1,396 of 1,920 generations (an API limit was reached). Unjudged rows are not imputed, and coverage is balanced across conditions.
- The ablation judge (Qwen3.5-122B) agreed with the first judge on deceptive vs not (kappa 0.955 on 376 items).

See the [integrity report](Results/Results_backup/drive-download-20261124T235841Z-1-001/integrity_report.json).

## Repository map

```text
Data/                  DPD-80 dataset (CSV and source workbook)
Notebooks/             Factorial experiment, random-direction control, ablation, transfer
Results/figures/       All figures, grouped by experiment
Results/*.csv          Factorial analysis tables
Results/baselines/     Random-direction and LLM-judge tables
Results/Results_backup/  Steering and ablation outputs, judge files, GPU notebook
deception-detection/   Apollo Research's linear-probe codebase
context_probe.py       DPD-80 loader for Apollo's codebase
```

`deception-detection/` is the upstream code for [Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407). To use DPD-80 with it, place [context_probe.py](context_probe.py) and the [dataset CSV](Data/Final_Probe_Dataset.csv) as described at the top of the loader.

The notebooks are Colab and Modal workflows that read model weights, activations and intermediate files from external storage, so they cannot be rerun end to end from this checkout alone.

## Why this matters

A monitor may treat a high deception score as evidence that an agent is lying. Here an honest agent under incentive pressure is flagged about as often as a neutral-context liar. Monitor builders should vary context independently from truthfulness, report false-positive rates under pressure, and compare detectors against random-direction and task-trained baselines.
