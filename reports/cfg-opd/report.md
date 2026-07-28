# Does branch-aware matching make diffusion guidance more reliable?

Image generators often strengthen a prompt by combining a positive prediction with a negative one, but a student model can imitate the combined answer while learning those two ingredients badly. The paper argues that this hidden ambiguity makes distilled models fragile when users change the strength of the guidance. We tested whether teaching the positive prediction and its direction away from the negative prediction fixes that problem.

**Verdict: Partially reproduced.**

In a downscaled public reference-style setup, Positive–Direction Matching (PDM) reduced high-guidance degradation and the negative branch stayed closer to its teacher. The exact rising-negative-error dynamic was absent, and low-side robustness was mixed.

![PDM reduced excess guided error by 20.0%](images/headline_excess.svg)

**How to read this:** both students trained at guidance 2.0. Moving to 2.5 increased normalized teacher-matching error by 0.000638 for naive matching and 0.000510 for PDM—a **20.0% reduction in excess degradation**. PDM won this paired comparison in 7 of 8 seeds.

## Question and public substitution

Classifier-free guidance combines a positive and negative prediction. Matching only that combination is underdetermined: one branch can become wrong if the other compensates. PDM instead matches the positive prediction and the *difference* between branches:

```python
positive_loss = mse(student_positive, teacher_positive)
direction_loss = mse(student_positive - student_negative,
                     teacher_positive - teacher_negative)
loss = positive_loss + direction_loss
```

The authors' reference-style demonstrations and FLUX.2-klein-4B recipe were not public. We therefore froze Stable Diffusion 1.5, used a public IP-Adapter teacher conditioned on one of six public-domain/CC0 Wikimedia artworks, and trained only rank-8 LoRA attention weights in text-only students. The set contains 24 training and 12 held-out style–prompt pairs. Each objective ran 320 updates with eight independent replicas (seeds 42–49); paired objectives used identical schedules, student-visited rollout depths, prompt order, and noise seeds.

The outcome metric is normalized mean-squared error (NMSE) between student and reference-conditioned teacher noise predictions. It directly probes the paper's identifiability claim, but it is not an image-quality or human-preference score.

## Finding 1: negative-branch asymmetry was weaker but present

![Negative-branch training dynamics](images/negative_branch_dynamics.svg)

PDM's late-window negative-branch NMSE was **0.000766**, versus **0.000886** for naive matching—a 13.6% reduction. Positive-branch errors were much closer (0.000615 versus 0.000638), so naive matching's larger deficit was concentrated in the unsupervised negative branch. This aligns with the claimed branch asymmetry.

The stronger paper dynamic did not appear: averaged negative error fluctuated with rollout state and declined overall rather than rising while positive error fell. Under this smaller backbone and 320-step schedule, the mechanistic claim is therefore **partially aligned**, not a full replication of the published trajectory.

## Finding 2: robustness improved mainly above the training scale

![Guidance-scale sweep](images/guidance_sweep.svg)

At guidance 2.5, PDM reduced absolute guided NMSE by **8.7%** (0.002260 versus 0.002475). At the matched scale 2.0 it was 4.8% better, and at 1.5 it was 0.7% better. At 1.0, however, PDM was **2.4% worse**. Thus the paper's robustness claim is supported on the high side of this narrow sweep, but not uniformly across all mismatches.

The paper's dense-video table reports a dramatic low-side shift: naive FVD 67.44→507.70 versus PDM 58.65→60.97 when guidance moves 5→1. Our metric, task, backbone, and shift direction differ, so these numbers establish the target claim rather than a like-for-like benchmark.

![Paired seed changes](images/paired_seeds.svg)

Seven paired seeds improved at guidance 2.5; one regressed by 3.4%. The spread argues against treating the mean as a deterministic property of one training run.

## Controls isolate the useful structure

![Objective controls](images/objective_controls.svg)

Positive-only matching was worst at guidance 2.5 (0.003487), showing that the positive branch alone is insufficient. Independently matching both branches improved on naive matching but reached 0.002734, still 21.0% worse than PDM. In this setup, explicitly preserving the branch *direction* was more effective than generic branch supervision.

## Claim-level assessment

| Claim | Paper evidence | Observed evidence | Assessment |
|---|---|---|---|
| Naive matching creates negative-branch asymmetry | Positive error falls while privileged negative error rises; PDM suppresses it | Naive late negative NMSE was 15.7% above PDM while positive NMSE was 3.8% above; no monotonic rise | Partially aligned |
| PDM reduces degradation under guidance mismatch | Dense-video FVD shift: naive +440.26, PDM +2.32 | γ 2→2.5 excess NMSE: naive 0.000638, PDM 0.000510 (20.0% less); γ=1 was 2.4% worse | Partially aligned |

## Scope, compute, and limitations

All formal evidence came from successful Kubernetes runs on **NVIDIA RTX PRO 6000 Blackwell** GPUs, with a peak of **16 GPUs concurrently allocated**. The paired naive/PDM jobs took 4m16s and 4m22s; the complete campaign, including controls and setup retries, spanned **0.50 wall hours**. The fixed command was `bash run.sh`.

This is a mechanism-focused reproduction, not a perceptual benchmark: it substitutes SD1.5/IP-Adapter for FLUX, one public image per style for unpublished demonstrations, short LoRA training for full distillation, and teacher-relative error for FID/FVD or human ratings. A full replication still needs the authors' demonstrations, model, schedule, and perceptual evaluation.

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/blob/main/notebooks/cfg_opd_reproduction.py)

Explore the embedded measurements in the [self-contained notebook](../../notebooks/cfg_opd_reproduction.py), inspect the [machine-readable summary](../../results/summary.json), or read the [paper](https://arxiv.org/abs/2607.24731).
