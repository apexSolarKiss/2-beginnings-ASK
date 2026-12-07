# A computed study using Ly and Gong’s model

These two fields test Fig. 3a and 3b of arXiv v3 on a regular subset of their coordinate lattices. They retain the original model, training data, seeded plane construction, learning rate, full-batch CPU update, precision and horizon. Their signed class rasters contain 342 × 342 newly trained starts each. The parent covers the positive quadrant of Fig. 3a. The inset independently samples Fig. 3b. Its smaller window here contains as many computed starts as the entire parent.

## Sources and reuse

Andrew Ly and Pulin Gong, *Fractal basin geometry and the limits to predictability and reproducibility in deep learning*. [Revised preprint](https://arxiv.org/abs/2510.05606v3) · [Version of record and rights](https://doi.org/10.1038/s42256-026-01336-3) · [Pinned research software](https://github.com/anly2178/riddled_basins_neural_network/tree/88cac9bc35e5133b1c9e438f795e70d9d1262532)

The source implementation is commit `88cac9bc35e5133b1c9e438f795e70d9d1262532`. The files in `vendor/` reproduce the authors’ training and helper modules and checked-in synthetic training dataset. The upstream MIT notice and copyright are included as `vendor/LICENSE`. The program reads the source dataset and checks it against two consecutive seed-0 NumPy standard-normal draws of shape (8,1). SHA-256 of the source dataset is `90dca0d2b14b82dd957c1aedc23f18f83d65e7aaae2030119fc080515ca61e5a`. The extraction manifest for the PDF reference records its distinct provenance. Source links identify the upstream paper and code. No press photograph supplies pixels or classes to the computed study.

## Numeric and display contract

Start at the origin of four-weight space. NumPy RandomState(0) supplies the two orthonormal directions built in `mnn_main.py::run_imaging`. Initial weights are x times the parallel vector plus y times the transverse vector. The `fields/metadata.json` record includes the vectors, the input data, and the coordinate extents. Training uses 1 input, 2 tanh hidden units and 1 linear output, with the source’s scaling and no biases. Differentiate the full eight-observation MSE in binary64 and apply 1,000 gradient updates at learning rate 2.7. The wrapper calls the authors’ `train_step` and batches the independent starts in groups of 1,024. It compiles the successive updates into a single JAX loop for each group. The independent point replay calls a separately compiled individual update 1,000 times, one start per batch.

For each axis, take indices 0, 3, …, 1023 of the original inclusive 1,024-sample JAX coordinate vector. The `.npz` files preserve the resulting binary64 coordinates, source indices, raw classifications, four final weights and escape observations. The `.i8` files hold raw classes as signed 8-bit integers in row-major order, increasing x along columns and y along rows. PNGs flip rows for Cartesian viewing. They display the computed positive quadrant directly. For Fig. 3a the authors’ notebook reflects its quadrant about both axes, keeping the origin row and column once, to make a full field. A derived symmetrical view may use this display operation while crediting the actual number of trained points.

For weights (a,b,c,d), define d+ as the Euclidean norm of (a−b,c−d), and d− as the norm of (a+b,c+d). Classify P+ (+1) when d+ < 3 and d+ ≤ d−. Classify P− (−1) when d− < 3 and d− < d+. The exact origin stays at the origin and enters P+ via the authors’ tie convention. These are assignments at the 1,000-step horizon. The original white class groups every remaining endpoint. This study distinguishes the following diagnostics within that reference class.

- +2 means the maximum absolute weight was finite and above 10¹⁰⁰ at an observed training step, and the final state was nonfinite or its maximum absolute weight was still above that bound. This is observed extreme numerical growth. It is an operational proxy for divergence.
- 0 means a finite, unassigned endpoint without that escape condition.
- +3 means a nonfinite endpoint without a witnessed finite crossing of the escape threshold.

For comparison to the source's three displayed classes, fold 0, +2 and +3 into white. The reference image cannot validate the diagnostic subclasses. Grid membership counts, all raw-to-reference confusion counts, vertical-flip controls, and individual disagreements are recorded in `fields/`. All 65,649 parent and 32,018 inset off-plane labels met the escape rule. Five of these parent endpoints and seventeen of these inset endpoints remained finite above the threshold at the horizon. The rest became nonfinite after crossing the threshold.

## Measurement and limits

The parent agrees at 116,709 of 116,964 matched coordinates. The inset agrees at 116,476 of 116,964. The exact-agreement gate therefore remains open for both. Source labels were recovered from the losslessly encoded native class images of arXiv v3, ahead of page labels and outlines. They measure class correspondence, not equality of the final weight vectors that the authors’ run produced. A change in hardware, library build, or evaluation order may affect a sensitive trajectory. These measurements do not assign a cause to any particular disagreement.

The selected pair is horizontal, adjacent and inside the inset. To make selection reproducible, search for opposite labels that both match the native reference, nearest by midpoint to (2,1.4), the center of Fig. 3c. Both labels survived separate one-start replays twice. The pair was selected conditional on differing destinations. Sample prevalence and an uncertainty exponent require different experiments. `fields/pair.json` includes the projected and four-weight separation, coordinates, final distances and reference labels. Ten other fixed anchors reproduced their grid classes. An independent one-step analytic gradient at (2,1.4) agreed with the author update within 2.23 × 10⁻¹⁶ in the largest weight difference.

## Recompute

A local run used CPython 3.11.13 on arm64 macOS 26.6.2. NumPy, JAX and JAXlib match the authors’ published pins. Auxiliary versions in `requirements.txt` describe this run. The author lists SciPy 1.12.0 and tqdm 4.66.5. Neither implements this field’s differentiable update. Use a fresh output directory. The first command is a dependency installation.

```sh
python -m pip install -r requirements.txt
python compute.py pilot-replay --stride 33 --batch 1024
python compute.py fields-replay --stride 3 --batch 1024 --budget-cpu-seconds 900
python extract_arxiv_v3_reference.py 2510.05606v3.pdf reference-masks
python verify.py fields-replay reference-masks
```

Download the exact v3 PDF from the linked preprint and make Poppler’s pdfimages available for extraction. The extractor checks source identity. The generated comparison directory supplies both `arxiv-v3-fig3a-reference-outcomes.i8` and `arxiv-v3-fig3b-reference-outcomes.i8`. Before making either comparison, the verifier checks both masks against the SHA-256 identities in the distributed extraction manifest. Its JSON records those identities. The 32² pilot took 0.44 seconds of measured CPU time across both panels. Production took 19.57 seconds across both panels (20.22 seconds elapsed). Those stage times include classification and saving, and exclude import/startup. The checks retain measured coverage and preserve the individual discrepancies.
