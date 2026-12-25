# Arm A pilot on the Xavier (image-only OctreeNCA, feasibility first)

Scientific lead's direction of 17 Dec 2026: the first Arm A results on real development data come before
everything else. Choices covered by plan v1.2 or by upstream or standard-tool defaults are made here and
recorded, not asked. This page lists them. Real results, case identifiers and digests stay private (D31);
only aggregate figures go into a report.

## Code

| File | Role |
|---|---|
| `src/bowelnca/preprocess.py` | Plan section 4 steps 1 to 7 (NumPy, SciPy; SimpleITK for N4) |
| `src/bowelnca/arm_a.py` | Upstream model loading on Python 3.8, hierarchy, plan augmentation, EMA |
| `scripts/arm_a/run_arm_a.py` | Runner on the Xavier: `shape`, `preprocess`, `probe`, `train`, `evaluate`, `analyze`, `overlays` |
| `src/bowelnca/nets_v2.py` | D39: the two-way NCA ("v2"), the compact U-Net, their loss and patch rules |
| `scripts/arm_a/run_v2.py` | D39 runner: `probe`, `plan`, `train`, `twoscan`; scoring stays in `run_arm_a.py` |
| `src/bowelnca/failure_analysis.py` | Error decomposition and overlay drawing |
| `tests/python/test_preprocess.py`, `tests/python/test_arm_a.py`, `tests/python/test_nets_v2.py` | Synthetic tests |

The upstream OctreeNCA checkout stays separate, pinned at `0131eeb` (MIT, D12/D17). Nothing is copied or patched.

## Decisions taken under the direction (noted for the report)

| Topic | Choice | Basis |
|---|---|---|
| Python 3.8 compatibility | Upstream `src.*` modules are compiled with postponed annotations by an import hook restricted to the checkout. Matplotlib, torchio, torchvision, PIL and requests are fail-loudly stubs, as in the accepted CPU probe | Upstream uses 3.9+ annotations; the Xavier runs JetPack's Python 3.8. No upstream change |
| Orientation and plane | Canonical RAS (`nibabel.as_closest_canonical`). The thick axis is the axis with the largest spacing; the other two are in-plane. Arrays are stored (in-plane, in-plane, thick) | Plan 4.2, 5.4 |
| Resampling | In-plane 1.25 mm, through-plane kept. Image linear, label nearest. The grid starts at the original first voxel centre | Plan 4.3 |
| N4 | SimpleITK N4 with an Otsu mask, shrink 4, 4 x 50 iterations, convergence 1e-6, 200 Otsu bins | Plan 4.4 (settings fixed here) |
| Body mask | Otsu threshold, largest 3D component, holes filled per slice | Plan 4.4 |
| Intensity | Clip to body 1st and 99th percentiles, scale to [0, 1]; uniform body refused | Plan 4.5 |
| Model grid | Crop to the body box, centre-pad to one fixed shape: the largest body extent over the 50 development cases, rounded up to 16 in-plane and 4 through-plane. A body larger than the shape is refused, never cut | Plan 4.6 |
| Target | Source label 3 only, binary | D01 |
| Model | Upstream `train_prostate2.py`: `OctreeNCA3DPatch2`, `BasicNCA3DFast`, 5 levels, steps 10/10/10/10/20, in-plane halving at every level, z halving twice, 16 channels, hidden 64, fire rate 0.5, no normalization, separate models per level, training patches 80 x 80 x 6 at the two finest levels | Upstream default |
| Loss and optimizer | Dice + BCE, 1:1; Adam 1.6e-3, betas (0.9, 0.99); exponential LR 0.9999^8 per epoch; EMA 0.99 per epoch; batch 3 | Upstream nca trainer defaults |
| Augmentation | One per whole volume and epoch: in-plane rotation within ±10°, scale 0.9 to 1.1 around the centre, never through the thick axis, no flips; gamma 0.8 to 1.25 and Gaussian noise (SD 0.02) each with probability 0.5; a draw that loses more than 5 % of the target is redrawn | Plan 5.4 (gamma, noise and redraw limits fixed here) |
| Padding | Padded voxels are image 0, label 0. Upstream losses have no mask, so padding counts as background in the loss (recorded limitation) | Plan 4.6 |
| Design | Train on `train20`, evaluate on Selection30 (`validation10` plus the 20 `train40` cases not in `train20`), seed 42 | Plan 6.1 |
| Epochs | Upstream 2000, reduced only if the measured speed does not fit a 20-hour wall clock (below the 24-hour limit, `CLAUDE.md` rule 12). The probe measures seconds per step and peak GPU memory first; if memory does not fit, batch 1, then smaller patches | Upstream default; scientific lead's direction |
| Evaluation | EMA weights; sigmoid probability on the model grid, zero on padding, mapped linearly to the original acquisition grid and thresholded at 0.5 (`>`) there (D28, `bowelnca.inverse`); voxels outside the model grid are background. Dice and HD95 with `bowelnca.metrics` (D33); mean Dice with a 2000-resample case bootstrap 95 % interval | D28, D33, plan 6.1 and 7.3 |
| HD95 guard | The exact brute force is unchanged; the runner raises its pair limit from 250 million to 100 billion, because full-resolution bowel surfaces need about 3 billion pairs | D33 |
| Epochs run | 1100 of upstream's 2000. CPU augmentation, which the probe did not time, dominates the epoch, so 2000 would exceed the wall-clock limit. `run.json` keeps the first launch's value of 2000 | `CLAUDE.md` rule 12 |
| Second run | A new run from scratch at upstream's full 2000 epochs, because the first run's loss was still falling when it stopped. Augmentation now runs on 4 threads ahead of the GPU, with one seed per volume so the result does not depend on the thread count; the probe times the whole loop | Upstream default |
| Failure analysis | `analyze` compares Selection30 with `train20` (underfitting or overfitting) and splits the error by source label, distance, slice position and volume. Other thresholds and the largest-component variant are diagnostics, never the reported result | Plan 7.3, D28 |
| Body directions | The dataset paper describes a coronal acquisition, but the NIfTI headers name the slice axis superior. `axes` therefore finds the true directions from organ centroids in the development labels (stomach, rectum, ascending, transverse and descending colon) and refuses if fewer than 80 % of the cases agree. `regions` and `review` use only these directions. Dice, HD95, the split strata, resampling and augmentation depend on which axis is thick, not on its name, so they are unaffected | Dataset paper, DOI 10.1038/s41597-025-04760-z |
| Review PDF | `review` writes one private PDF for the scientific lead: the five lowest (or, with `--highest`, the five highest) Selection30 cases, then named development cases, as plain and outlined slices. It refuses any case outside the development set | Scientific lead's request |
| Image-only Arm D | Same model, cases, seed, epochs, batch order and augmentation draws as Arm A; the output has four softmax classes. Loss: Dice averaged over the three foreground classes + cross entropy, 1:1, because upstream offers only sigmoid Dice + BCE. The Dice term keeps the Arm A form (whole batch, smooth 1). `context` builds the class labels and refuses unless class 1 equals the stored Arm A target voxel for voxel. With 16 channels in total, Arm D has 11 hidden channels and Arm A 14 (recorded limitation) | D35, plan 3.1; nnU-Net practice for the background class |
| Slice-direction check | Code reading: padding, rotation and scaling, patches and the octree all treat the last stored axis as the slice axis, which is the true front-to-back axis. Two upstream defaults treat the end slices unevenly: independent uniform patch offsets at two levels put the first and last of 32 slices in 1 % of training patches against 27 % in the middle, and nearest downsampling reads only slices 0, 4, 8 and so on at the coarse levels. `slices` reports Dice and recall by slice, and `shift` moves the volume along the slice grid to test whether either default, or a learned position prior, loses the back. The figures stay private (D31). No fault in the slice handling was established, so Arm D continues; the slice shift that followed is D36 | Scientific lead's request, 23 Dec 2026 |
| Slice shift (D36) | `--slice-shift 3` moves each augmented volume by -3 to +3 whole slices after rotation and scaling; opened slices are zero. The shift has its own random stream, so rotation, scale, gamma and noise match the unshifted run with the same seed unless a redraw occurs. With the flag, the loss sees only slices that hold image data: neither the opened slices nor the original centre padding count, because the model cannot tell them apart. The loss itself is unchanged and is applied to the remaining voxels of the batch; a batch that lies entirely in padding contributes nothing. Without the flag, training is identical to the earlier runs. `run.json` records the range, and a resume with another range is refused | D36, approved 23 Dec 2026 |
| Contrast step (D37) | `--clahe` applies mild CLAHE (scikit-image defaults: clip limit 0.01, 256 bins) inside each slice of the stored normalized image, before augmentation and at every later prediction of the run. Tiles are an eighth of the model grid and one slice deep. The whole volume goes in at once, because a call per slice would also stretch each slice to its own range. scikit-image 0.21 maps slice k with the histograms of slice k - 1 at that tile depth, so each slice is entered twice and the second copy kept; the result matches slice-wise CLAHE on one scale to within 0.015 on a synthetic volume. The stored derived data are unchanged | D37, approved 24 Dec 2026 |
| Dark and bright bowel | `brightness` reports recall on target voxels below and above the median target intensity of `train20`, both measured on the stored image without CLAHE, so two runs are split at the same voxels. It also gives Dice and recall for the darker and the lower-contrast half of the Selection30 cases; contrast is the target mean minus the mean of the other body voxels within 10 mm in-plane, and separation is its size without the sign. With `--baseline`, the recall differences are paired per case | Scientific lead's request, 24 Dec 2026 |
| Arm D with 19 channels (D38) | `--channels 19` keeps 14 hidden channels in Arm D, as in Arm A. The model has 20,900 parameters against 17,600, because every layer that reads the channels grows. `run.json` records the channel count, later steps read it from there, and a resume with another count is refused | D38, 24 Dec 2026 |
| Paired comparison | `compare --baseline RUN` reports the per-case Dice difference on Selection30 (original grid) and for the front, middle and back thirds (model grid), each with a 95 % bootstrap interval over the cases (2000 draws, seed 42). The interval does not cover the randomness of training, because each arm has one seed | Scientific lead's request, 23 Dec 2026 |
| Isolated labels | `isolated` lists label 3 components that no chain of gaps up to 10 mm joins to the largest one, and nearly filled rectangles (at least 90 % of the box, 4 voxels a side), in a private CSV and PDF. No mask is edited | Scientific lead's request, 23 Dec 2026 |
| Run record | `run.json` per run with commits, partition and split-manifest digests, seed, environment, configuration, steps, memory and wall clock (`CLAUDE.md` rule 10). Binding to the P8 run manifest needs the split manifest, which stays off the Xavier; recorded as a follow-up | Rule 10, D31 |

## v2 phase (D39)

Data, seed, preprocessing, augmentation, slice shift, evaluation and the rule that padded slices stay out of the
loss are those of Arm A with the slice shift. What D39 leaves open is fixed here, before training.

| Topic | Choice | Basis |
|---|---|---|
| Update step | The update rules are evaluated only at the cells that the random mask (fire rate 0.5) keeps, because the others are multiplied by zero. The result is identical to updating every cell; about half of the arithmetic is saved | Tested against the dense update |
| Memory | Gradient checkpointing at every NCA step. Prediction runs on the whole volume and evaluates 400,000 cells at a time, which does not change the result | D39 |
| Precision | Full precision if at least 20,000 iterations then fit 95 % of 72 hours, otherwise mixed precision (float16 with loss scaling). `probe` times 100 iterations of each and `plan` applies the rule. Predictions always use full precision | D39 |
| Iteration | v2: one volume, level 0 on one 128 x 128 patch with every slice. U-Net: two patches of 160 (left-right) x 192 (up-down) x 32. Every second patch is centred on a random target voxel, the others lie anywhere | D39 |
| Loss | Dice + BCE per level, weights 1, 1/2, 1/4, 1/8, 1/16 divided by their sum. Coarse targets are the mask averaged over real voxels, and a coarse voxel counts by its share of real slices | D39, D36 |
| Optimizer | AdamW, 1e-3 to 1e-5 (cosine per iteration), weight decay 1e-5, gradient norm clipped at 1.0 | D39 |
| Weight averaging | v1 averages over 100 of its 2,000 epochs, 5 % of the run. The new runs keep that share, updated at every iteration. A fixed 0.99 per epoch would leave a large part of the starting weights in the average of the short two-scan test | Upstream default, rescaled |
| U-Net length | 20,000 iterations of two patches: 2,000 passes over `train20`, as v1 | Same number of passes |
| U-Net prediction | Sliding window of the training patch size with half overlap and Gaussian weights, because instance normalization depends on the size of what it sees | nnU-Net default |
| Two-scan test | Lowest-numbered `train20` case of each in-plane spacing group; no augmentation; Dice at 0.5 on the 1.25 mm grid with the averaged weights, checked ten times. The test ends early when both scans reach 0.95. v2 sets its iterations to 90 % of 6 hours at the probed pace. v1 keeps its own recipe; the two scans fill the 20 places of `train20`, so its epochs and schedule do not change | D39 |
| Resume | Every sample and every random update depends only on the iteration number, so a resumed run equals an uninterrupted one | Tested |

## Not done in the pilot (follow-ups)

- QC overlays for every development scan for the scientific lead (plan 4.9) come from `overlays` and stay on the device; they follow the pilot instead of being a gate before this pilot, under the 17 Dec direction.
- Padded-voxel loss masking.
- P8 run-manifest records.
