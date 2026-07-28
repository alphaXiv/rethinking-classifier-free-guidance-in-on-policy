# Reproducing branch-aware guidance distillation

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/blob/main/notebooks/cfg_opd_reproduction.py)

This repository is a public, claim-level reproduction of [*Rethinking Classifier-Free Guidance in On-Policy Diffusion Distillation* (arXiv:2607.24731)](https://arxiv.org/abs/2607.24731). We tested whether naive matching neglects the negative prediction branch and whether Positive–Direction Matching (PDM) is more robust when inference uses a different guidance strength.

**Assessment: partially reproduced.** PDM reduced late negative-branch normalized error by **13.6%** and reduced the excess error induced by shifting guidance from 2.0 to 2.5 by **20.0%**, winning 7/8 paired seeds. The naive negative branch remained materially worse, as predicted, but did not rise monotonically; PDM was also 2.4% worse at guidance 1.0, so the robustness benefit was not uniform.

The paper's dense-video experiment reports FVD changing from 67.44 to 507.70 for naive distillation and 58.65 to 60.97 for PDM when inference guidance moves from 5 to 1. Our downscaled reference-style test uses a different, teacher-relative metric: excess guided NMSE was 0.000638 for naive matching versus 0.000510 for PDM when moving from 2.0 to 2.5.

We substituted Stable Diffusion 1.5 plus a public IP-Adapter for the unavailable FLUX.2-klein-4B setup, and six public-domain/CC0 Wikimedia artworks for the unpublished 24 reference demonstrations. Frozen base weights and rank-8 LoRA adapters were trained for 320 steps on 24 style–prompt pairs and evaluated on 12 held-out pairs. Formal runs used Kubernetes, up to **16 NVIDIA RTX PRO 6000 Blackwell GPUs concurrently**, and **0.50 elapsed wall hours** for the complete campaign.

- [Illustrated report](reports/cfg-opd/report.md)
- [Self-contained marimo walkthrough](notebooks/cfg_opd_reproduction.py)
- [Machine-readable summary](results/summary.json)

## Experiment log

Every formal node inherited the exact run command `bash run.sh`; objective changes live in committed configuration or code.

| Branch / experiment | Purpose or change | Exact run command | Assessment / outcome | Compute |
|---|---|---|---|---|
| `main` | Reader-facing publication surface | Not run as an experiment (publication surface) | Report, notebook, and reusable implementation | — |
| [Naive composed matching](https://github.com/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/tree/orx/naive-seed-42-corrected-launcher) | Match the CFG-composed teacher output | `bash run.sh` | Successful; late negative NMSE 0.000886, γ=2.5 guided NMSE 0.002475 | Kubernetes; 8× RTX PRO 6000 Blackwell; 4m16s |
| [Positive–Direction Matching](https://github.com/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/tree/orx/pdm-seed-42-corrected-launcher) | Match the positive branch and branch direction | `bash run.sh` | Successful; late negative NMSE 0.000766, γ=2.5 guided NMSE 0.002260 | Kubernetes; 8× RTX PRO 6000 Blackwell; 4m22s |
| [Positive-only diagnostic](https://github.com/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/tree/orx/positive-only-diagnostic) | Remove all negative/direction supervision | `bash run.sh` | Successful diagnostic; γ=2.5 guided NMSE worsened to 0.003487 | Kubernetes; 8× RTX PRO 6000 Blackwell; 3m50s |
| [Independent branch matching](https://github.com/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/tree/orx/independent-branch-matching-control) | Match positive and negative branches separately | `bash run.sh` | Successful control; γ=2.5 guided NMSE 0.002734, worse than PDM | Kubernetes; 8× RTX PRO 6000 Blackwell; 4m21s |

## Reproduce or inspect

The public substitutions are declared in `configs/experiment.json` and `data/styles.json`. Set `objective` to `naive`, `pdm`, `ibm`, or `positive`; the fixed launcher installs pinned dependencies and starts eight independent paired replicas:

```bash
bash run.sh
```

The expensive results are already embedded in the report and notebook. To regenerate the SVG figures from the checked-in summary:

```bash
node scripts/make_figures.js
```

The implementation is MIT licensed. Reference images are fetched at run time from their Wikimedia file pages and are not redistributed.
