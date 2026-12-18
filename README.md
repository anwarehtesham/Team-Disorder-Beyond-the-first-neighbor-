# Microscopy Hackathon 2026
## Beyond the First Neighbour: How Far Must a Learned Descriptor Look?
**Ehtesham Anwar and Soham Pal**

*Challenge 2.6: Automated learning of atomic or mesoscale descriptors*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anwarehtesham/Team-Disorder-Beyond-the-first-neighbor-/blob/main/notebooks/Which_Neighbours_Matter_Colab.ipynb)

- **2-page summary:** [Beyond_the_First_Neighbour.pdf](Beyond_the_First_Neighbour.pdf)
- **~2-minute video:** *(https://youtu.be/YmsvbZj-s9Y)*
- **Run it yourself:** click the Colab badge above (no downloads or uploads needed)

> **In one sentence.** A first-neighbour descriptor loses sensitivity once an interaction reaches beyond its cross, and the challenge-style k-means window codebook does worse; a descriptor whose reach matches the interaction finds it with no symmetry or geometry told to it, estimates couplings it never saw, and costs the same as the 12 bins, needing only a refit on unlabeled images in a new situation.

## Notes
- Everything is **simulated inside the code**. There is no external dataset to download.
- `notebooks/Which_Neighbours_Matter_Colab.ipynb` is the **main deliverable**: a self-contained Colab notebook with the eight original experiments and their plots, developed by Ehtesham Anwar. `src/colab_all_in_one.py` is the same code as one script.
- `src/pilot.py` is the feasibility pilot, included **unchanged**. Its STM-like renderer, projection to one value per atom, 12-bin physics codebook, conditional-weight regression and shuffle-noise selection of learned directions are the foundation of the descriptors used here (copied into the notebook so it is self-contained).
- `src/beyond_first_shell.py` is a supplementary validation that runs directly on `pilot.py` (3 seeds); its outputs are in `results/supplementary/` and `figures/supplementary_*.png`. The eight original experiments come from the notebook. The [noise validation](#noise-validation) uses a separate set of 24 seeds per family.
- `results/` holds the saved outputs of our run (two seeds). The notebook skips finished seeds, so with these files in place it redraws every figure in a few seconds without re-simulating (figures are written to `results/`).
- Parts of the code and of the write-up were developed with the help of an AI assistant (Claude, Anthropic); the experiments were run and checked by the authors.

## Introduction
Atomically resolved microscopy turns a surface into a map of individual atoms, and the way those atoms arrange themselves encodes the interactions between them. Recovering interaction strengths from such images is the inverse Ising problem [3]. A powerful approach compares histograms of small local motifs, such as an atom and its four touching neighbours, between experiment and simulation using a statistical distance [1]. It works well when the relevant physics lives inside the chosen motif, but the motif must be known in advance: the physics is imposed rather than learned.

Challenge 2.6 asks for the opposite: descriptors that are learned automatically, respect symmetry, compete with physics-based ones, and still work in new situations such as an added longer-range interaction [2]. We chose this problem because it exposes a simple but untested weak point. The 12-bin first-neighbour codebook (an atom plus its four arms) contains only three kinds of atom pair, at offsets (1,0), (1,1) and (2,0); the first pair it cannot see directly is the **knight's move (2,1)**. A first-neighbour descriptor should therefore lose sensitivity as soon as an interaction reaches beyond it, and many real systems, such as the challenge's FeSeTe surface, relaxors and glasses [1], have interactions whose range is not known beforehand.

We turned this expectation into controlled tests: one hidden interaction is placed **inside** or **outside** the cross, and we ask how far a descriptor must reach to detect it, whether it survives a new situation without labels, how it compares with the challenge's own baselines, whether it estimates couplings it has never seen, and whether it finds symmetry instead of having it imposed.

## Method
We simulate 30x30 periodic lattices of two atom types (45% bright) with swap dynamics (fixed composition). The energy is H/kT = sum of (strength x unlike pairs) over touching bonds plus one hidden bond class: diagonal pairs (range 1, inside the cross), the knight's move (range 2) or the jump (3,1) (range 3). The simulator works for any interaction range and passes a brute-force energy self-test (run automatically in the notebook). Each lattice is rendered as an STM-like image (noise 0.12 or 0.30) and reduced to one amplitude per atom.

Descriptors compared: the **12-bin physics codebook**; a **k-means codebook of 3x3-atom windows** in the style of the challenge notebook (codewords learned once from unlabeled images, then frozen; 12 or 100 codewords); **pair correlations with reach 1, 2 or 3** steps; and **learned directions** (hide-one-atom regression, then an SVD keeping only directions above a shuffled-image noise floor; no labels). An unknown image is assigned to the nearest reference simulation (chance 33% for three strengths, 50% for presence versus absence); unseen couplings are estimated by ridge regression. All results are mean ± standard deviation over two seeds.

## Results
**1. Reach must match range.** When a hidden pair lies outside the cross, the 12-bin codebook stays below 80% correct up to a total hidden strength T = 1.0, whereas pair correlations reach 80% at T of about 0.58 and learned directions at about 0.45; inside the cross all three succeed at T of about 0.3-0.4.

![Experiment 1](figures/fig_1_sensitivity.png)

**2. A staircase in reach.** Placing the interaction at range 1, 2 and 3 and limiting a descriptor's reach to 1, 2 or 3 steps: range 2 rises from 52% (reach 1) to 86% (reach 2), while range 3 stays near 49% at reach 2 and jumps to 83% at reach 3. The 12 bins are fine for range 1 (94%) but weak for range 2 (67%) and range 3 (44%).

![Experiment 2](figures/fig_2_window_reach.png)

**3. A new situation needs refitting, not relabelling.** Directions frozen from the other world score only 53-58%, but refitting them on the new world's own unlabeled images restores 91-95%. At noise 0.30 the refit is unstable in the outside world (61 ± 16%), where plain pair correlations (79%) are the robust choice.

![Experiment 3](figures/fig_3_frozen_vs_refit.png)

**4. Against the challenge's own baselines.** In the knight's-move world our reach-2 descriptor identifies the hidden strength 86% of the time, against 67% for the 12-bin physics codebook and 42% (50% with 100 codewords) for the k-means window codebook. Inside the cross it ties the 12 bins (94%) and beats k-means (66-72%).

![Experiment 4](figures/fig_4_baselines.png)

**5. Couplings never seen in training.** A ridge model trained on one grid of couplings and tested on strengths never used in training explains 72% of the variance of the hidden strength with reach-2 correlations, against 35% for the 12 bins (59% versus 18% at noise 0.30).

![Experiment 5](figures/fig_5_unseen_couplings.png)

**6. Symmetry discovered, not imposed.** The 12 bins, symmetric by construction, cannot tell a horizontal-strong world from its 90-degree-rotated twin (54%, chance), whereas our descriptor can (100%). The learned weights of offsets (0,1) and (1,0) are nearly equal in a symmetric world (0.115 and 0.104; the renderer's background is not perfectly symmetric) and split in a lopsided one (0.176 and 0.038).

![Experiment 6](figures/fig_6_symmetry.png)

**7. Efficiency.** From raw image to descriptor: 0.52 ms for ours and 0.58 ms for the 12 bins, against 6.3-7.3 ms for the k-means windows, about 12-14 times slower (timings are machine-dependent).

![Experiment 7](figures/fig_7_efficiency.png)

**8. Which neighbours matter.** Switching on the hidden knight's-move interaction changes the pair correlations at almost every offset, because the effect spreads through intermediate atoms, whereas the learned conditional weights change mostly at the four knight offsets themselves: 72% of the total change lands on them, against 52% for plain correlations (even spread: 33%; 66% versus 51% at noise 0.30).

![Experiment 8](figures/fig_8_which_neighbours.png)

### Summary table (image noise 0.12; hidden strength identified; chance 33%)
| Descriptor | Pair inside cross (%) | Pair outside cross (%) | Unseen couplings R² | ms per image |
|---|---|---|---|---|
| 12-bin physics codebook | 94 ± 4 | 67 ± 4 | 0.35 | 0.58 |
| k-means windows, 12 codewords | 66 ± 1 | 42 ± 1 | - | 6.3 |
| k-means windows, 100 codewords | 72 ± 1 | 50 ± 2 | - | 7.3 |
| **Ours: pair correlations, reach 2** | **94 ± 3** | **86 ± 1** | **0.72** | **0.52** |

## Noise validation

Page 2 of the [report](Beyond_the_First_Neighbour.pdf) tests soft weighting over 31 Gaussian noise levels from 0.00 to 0.60. We used 24 new seeds per family (22–45), with 54 fitting images, 54 references and 90 held-out tests per seed. The original hard cutoff falls back to all correlations when no directions survive. The soft filter uses the same shuffle scale and weights each coordinate continuously.

- At noise 0.30, knight-move accuracy increased from **73.3% to 84.1%**, and the standard deviation across seeds fell from 15.9 to 3.8 points.
- With the interaction family fixed, a soft filter trained at 0.12 transferred well when we updated only the reference simulations to match the known test noise. Across 0.30–0.50 this gave 79.0% for knight moves and 83.6% for diagonals, compared with 78.3% and 83.0% after full refitting.

[Per-seed counts](results/noise_sweep.csv) record correct predictions out of 90. `matched` refits at each noise, `frozen` retains the 0.12 model and reference library, and `recalibrated` updates just the references. `rank` counts directions retained by the hard filter. The summary resamples whole seed trajectories to preserve pairing across methods and noise levels.

```bash
python3 src/noise_sweep.py  # summarize saved counts and paired intervals
python3 src/noise_sweep.py --simulate rerun.csv --workers 4  # optional fresh simulation
typst compile report.typ Beyond_the_First_Neighbour.pdf
```

The [editable source](report.typ) reads the saved counts and experiment 8 maps. The PDF was built with Typst 0.15.1 and Source Sans Pro. The original notebook and its saved outputs are unchanged.

## Discussion and Conclusions
A first-neighbour codebook is not useless: it is as good as anything when the physics lives inside it. But it loses sensitivity as soon as an interaction reaches beyond it, and in our setup the challenge-style k-means window codebook is weaker still. A descriptor whose reach matches the interaction, refit on unlabeled images when the situation changes, finds the hidden interaction, estimates couplings it never saw and recovers symmetry, at the cost of the 12 bins. This gives a simple rule of thumb: **the descriptor must reach as far as the interaction.**

**Honest limits.** The data are simulated with a simplified renderer; the original eight experiments use two seeds and coarse parameter grids, so differences of a few points are noise. The k-means baseline uses codewords learned once from unlabeled images and then frozen, whereas the challenge notebook refits k-means on each target image (a different protocol). Experiment 5 uses a linear estimator and tests values between the training values, not far outside them. Experiment 3 uses the original hard cutoff. Its high-noise instability motivated the separate noise validation above. The 12 bins are not blind outside the cross (they stay above chance), only much less sensitive. Only pair features and one hidden interaction at a time are tested. **Next:** run on the challenge notebook's own FeSeTe images, add four-spin terms, and add misspecification tests and split-image uncertainty as in Valleti et al.

## How to run
**In Colab (easiest).** Click the badge at the top, then *Runtime > Run all*. About 3 minutes per seed on a laptop-class CPU; Colab's free CPU is usually slower, so allow 10-15 minutes for the default two seeds (set `SEEDS = [0]` in the first code cell for a quicker look). Finished seeds are saved in `results/`, so a disconnect does not lose progress.

**Locally.**
```bash

git clone https://github.com/anwarehtesham/Team-Disorder-Beyond-the-first-neighbor-.git
cd Team-Disorder-Beyond-the-first-neighbor-
pip install -r requirements.txt
python3 src/colab_all_in_one.py        # reuses the saved results/ and redraws every figure (a few seconds)
```
Delete the `results/*.json` files to re-simulate everything from scratch.

**Supplementary validation on the pilot (3 seeds, about 3 minutes; add `--quick` for a 30-second check).**
```bash
python3 src/beyond_first_shell.py --out results/supplementary
```

## Repository structure
```
README.md
Beyond_the_First_Neighbour.pdf        2-page summary
requirements.txt
notebooks/Which_Neighbours_Matter_Colab.ipynb   main notebook (8 experiments, plots)
src/colab_all_in_one.py               same code as one script
src/pilot.py                          feasibility pilot by Ehtesham Anwar (unchanged)
src/beyond_first_shell.py             supplementary validation built on pilot.py
figures/                              fig_1 ... fig_8 (experiments), paper/ (original summary figures), supplementary_*.png
results/                              saved outputs of our run (JSON per seed, summary.csv, supplementary/)
```

## References
[1] Valleti, M., Vlcek, L., Ziatdinov, M., Vasudevan, R. K. and Kalinin, S. V. "Reconstruction and uncertainty quantification of lattice Hamiltonian model parameters from observations of microscopic degrees of freedom." *J. Appl. Phys.* 128, 214103 (2020).

[2] Vasudevan, R. K. "Challenge 2.6: Automated learning of atomic or mesoscale descriptors." Microscopy Hackathon 2026, challenge materials and FeSeTe notebook (2026).

[3] Nguyen, H. C., Zecchina, R. and Berg, J. "Inverse statistical problems: from the inverse Ising problem to data science." *Adv. Phys.* 66, 197-261 (2017).

## Credits
Challenge and FeSeTe notebook: Rama K. Vasudevan (ORNL). Pilot pipeline (`src/pilot.py`): Ehtesham Anwar. Experiments, notebook and write-up: Ehtesham Anwar. Statistical-distance framework: Valleti et al. [1]: Soham Pal. Read the outcomes and discussion.
