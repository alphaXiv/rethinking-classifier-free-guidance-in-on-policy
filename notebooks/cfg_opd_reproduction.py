import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # A hands-on reproduction of branch-aware diffusion distillation

    Image generators commonly strengthen text guidance by combining a positive
    and negative prediction. A student can match that combination even when the
    two predictions are individually wrong, making it fragile when guidance is
    changed later. This notebook walks through a public, downscaled test of the
    paper's proposed Positive–Direction Matching (PDM) remedy.

    **Verdict: partially reproduced.** PDM reduced the negative-branch error and
    high-side guidance degradation, but the exact rising-negative-error trajectory
    was absent and performance at guidance 1.0 was slightly worse.

    ![Primary result](https://raw.githubusercontent.com/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/main/reports/cfg-opd/images/headline_excess.svg)
    """)
    return


@app.cell
def _():
    results = {
        "naive": {
            "late_positive": 0.0006378704,
            "late_negative": 0.0008864033,
            "guided": {1.0: 0.0012620955, 1.5: 0.0014440807, 2.0: 0.0018372084, 2.5: 0.0024751756},
        },
        "pdm": {
            "late_positive": 0.0006145958,
            "late_negative": 0.0007661322,
            "guided": {1.0: 0.0012920115, 1.5: 0.0014346593, 2.0: 0.0017496972, 2.5: 0.0022600426},
        },
        "independent": {
            "late_positive": 0.0006246625,
            "late_negative": 0.0007969017,
            "guided": {1.0: 0.0013365749, 1.5: 0.0015561822, 2.0: 0.0020191118, 2.5: 0.0027342947},
        },
        "positive_only": {
            "late_positive": 0.0006419409,
            "late_negative": 0.0009193901,
            "guided": {1.0: 0.0014831986, 1.5: 0.0017897775, 2.0: 0.0024027786, 2.5: 0.0034867108},
        },
    }
    return (results,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. What is identifiable?

    Let the positive and negative student errors be \(e_+\) and \(e_-\).
    Naive guidance-composed matching constrains only
    \(\gamma e_+ + (1-\gamma)e_-\). Many pairs of errors can cancel at the
    training guidance \(\gamma\), so the individual branches are not identified.

    PDM replaces that single constraint with two meaningful targets:

    ```python
    loss = mse(student_positive, teacher_positive)
    loss += mse(student_positive - student_negative,
                teacher_positive - teacher_negative)
    ```

    Matching the positive branch and the direction between branches determines
    both ingredients without privileging one fixed inference guidance scale.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Public experimental setup

    - **Backbone:** frozen Stable Diffusion 1.5
    - **Privileged teacher:** public IP-Adapter conditioned on six
      public-domain/CC0 Wikimedia artworks
    - **Student:** text-only rank-8 LoRA attention adapters
    - **Data:** 24 training and 12 held-out style–prompt pairs
    - **Optimization:** 320 steps at guidance 2.0, on student-visited rollout states
    - **Replication:** eight paired seeds (42–49) per objective
    - **Compute:** Kubernetes; peak 16 NVIDIA RTX PRO 6000 Blackwell GPUs;
      complete campaign 0.50 elapsed wall hours

    This substitutes public, small components for the paper's unavailable
    FLUX.2-klein-4B reference demonstrations. The metric is normalized
    teacher-prediction error, not visual quality.
    """)
    return


@app.cell
def _(mo):
    guidance = mo.ui.slider(
        start=1.0,
        stop=2.5,
        step=0.5,
        value=2.5,
        label="Inference guidance",
        show_value=True,
    )
    guidance
    return (guidance,)


@app.cell
def _(guidance, mo, results):
    selected_guidance = float(guidance.value)
    guidance_rows = [
        {
            "objective": name.replace("_", " ").title(),
            "guided NMSE": values["guided"][selected_guidance],
            "change vs naive": f"{100 * (values['guided'][selected_guidance] / results['naive']['guided'][selected_guidance] - 1):+.1f}%",
        }
        for name, values in results.items()
    ]
    mo.vstack(
        [
            mo.md(
                f"### Held-out comparison at guidance {selected_guidance:.1f}\n"
                "Lower normalized error is better. Change is relative to naive matching."
            ),
            mo.ui.table(guidance_rows, selection=None),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. What happened during training?

    ![Negative branch dynamics](https://raw.githubusercontent.com/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/main/reports/cfg-opd/images/negative_branch_dynamics.svg)

    In the final 40-step window, PDM's negative-branch NMSE was **0.000766**
    versus **0.000886** for naive matching, a 13.6% reduction. Positive errors
    differed by only 3.8%. This localized the naive deficit to the branch that
    the composed objective does not identify, although neither average curve
    showed the paper's monotonic positive-down/negative-up pattern.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Guidance robustness and controls

    ![Guidance sweep](https://raw.githubusercontent.com/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/main/reports/cfg-opd/images/guidance_sweep.svg)

    PDM had 8.7% lower guided error at 2.5 and 4.8% lower error at the matched
    scale 2.0. Its advantage shrank at 1.5 and reversed at 1.0, where it was
    2.4% worse. The result supports high-side robustness, not a universal gain.

    ![Objective controls](https://raw.githubusercontent.com/alphaXiv/rethinking-classifier-free-guidance-in-on-policy/main/reports/cfg-opd/images/objective_controls.svg)

    Matching only the positive branch was worst. Matching both branches
    independently helped relative to naive matching, but remained worse than
    preserving their direction. That ordering supports the structure of PDM
    rather than merely adding another loss term.
    """)
    return


@app.cell
def _(mo):
    claim_rows = [
        {
            "claim": "Naive matching produces negative-branch asymmetry",
            "observed": "Naive late negative error 15.7% above PDM; no monotonic rise",
            "assessment": "Partially aligned",
        },
        {
            "claim": "PDM reduces guidance-mismatch degradation",
            "observed": "20.0% less excess error for 2.0→2.5; 2.4% worse at 1.0",
            "assessment": "Partially aligned",
        },
    ]
    mo.vstack(
        [
            mo.md(
                """
                ## 5. Claim-level verdict

                The evidence is mechanism-focused: it does not establish the paper's
                perceptual quality results on the original model and data.
                """
            ),
            mo.ui.table(claim_rows, selection=None),
            mo.md(
                """
                A full replication requires the authors' reference demonstrations,
                FLUX backbone, full optimization schedule, and image/video quality
                evaluation. The checked-in results are already sufficient to explore
                this reproduction; no expensive rerun is required.
                """
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
