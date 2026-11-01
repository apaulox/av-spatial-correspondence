# Research records

This index summarizes existing DenseSSL project files, evaluation records, and completed follow-up work. It was assembled on 2026-11-01 without retraining or reevaluating models. The [structured evidence](research-evidence.json) records source-file hashes and the numbers used in the README. Original local-workspace paths in that file identify provenance; they are not repository-relative links.

## Research progression

1. Preserve the imported DenseSSL implementation and its audio/video generation and visualization code.
2. Compare frozen DINOv2-register and DINOv3 visual backbones.
3. Study semantic attention pooling, shared contrastive projections, and pooling order.
4. Build image–mono single-head variants and native-map / 784 visual decoder conditioning.
5. Complete the multi/single × product–pool/pool–product comparison and compare with CCStereo.
6. Audit the seen/unseen split naming, prepare a genuine Category-A-only experiment, and compare A/B test groups.
7. Analyze representation roles through retrieval, stereo/image interventions, coarse performer positions, and single-instrument audio queries.
8. Inspect the generation pipeline using patch occlusion, listening demos, spatial diagnostics, and measured inference runtime.

## Reconstruction and ablation records

The table transcribes the existing local experiment-evaluation summary. Values are means over 104 generated test clips using the project's historical evaluator with normalization enabled. Results are historical observations, rather than a new benchmark or a ranking under a uniformly controlled protocol.

**Split correction:** the source Git snapshot's list named unseen1 is identical to the later seen1 definition. The Ours run with seed 6737642008972729775 and the corresponding CCStereo run were subsequently identified as seen-category runs. Other historical rows require run-specific provenance checks before their split can be certified. A run name containing unseen1 is insufficient evidence of category-unseen training.

| Configuration | Recorded condition | STFT ↓ | Envelope ↓ |
| --- | --- | ---: | ---: |
| DINOv2 ViT-B/14 with registers baseline | Historical baseline | 0.846291 | 0.131578 |
| Earlier DINOv3 multi-head | Earlier decoder / product → pool | 0.829156 | 0.130505 |
| Multi-head / 784 | Seed 42 | 0.840876 | 0.131803 |
| Multi-head / 784 | Seed 6737642008972729775 | 0.817257 | 0.128432 |
| Multi-head / 784 | Seed 8472947719116703939 | 0.827180 | 0.129577 |
| Multi-head / 784 | Seed 1357775871; run log ends at epoch 464 | 0.824499 | 0.130505 |
| Multi-head / 784, pool → product | Seed 6737642008972729775 | 0.830878 | 0.129352 |
| Semantic pooling control | DINOv2 with registers, average pooling, seed 42 | 0.848919 | 0.131058 |
| Semantic attention pooling | DINOv2 with registers, seed 42 | 0.848168 | 0.131216 |
| Shared projection, 512 channels | Both contrastive losses; pool → product | 0.822451 | 0.129860 |
| Shared projection, 384 channels | Both contrastive losses; pool → product | 0.822039 | 0.130138 |
| Aggregation multi-head control | Matched new seed convention; product → pool | 0.820313 | 0.130066 |
| Mono-only single-head, earlier decoder | Seed 16655445212791328023 | 0.827768 | 0.129317 |
| Mono-only single-head, earlier decoder | Seed 42 | 0.850235 | 0.131077 |
| Mono-only single-head / 784 | Seed 42 | 0.846344 | 0.131929 |
| Mono-only single-head / 784, pool → product | Seed 6737642008972729775 | 0.831159 | 0.129419 |
| Mono-only single-head / 784, product → pool | Seed 6737642008972729775 | 0.832363 | 0.130012 |
| Mono duplicated into two channels | No learned model | 1.098418 | 0.147931 |
| CCStereo | Seed 1357775871 | 0.826982 | 0.130625 |
| CCStereo | Seed 6737642008972729775; best epoch 214; training stopped during epoch 384 validation | 0.815594 | 0.130255 |

The multi-head / 784 seed-42, random-seed, and second-random-seed evaluations are also preserved as text files at the repository root. The later aggregation, single-head / 784, attention, and CCStereo entries come from local experiment records; some of their source implementations extend the migrated branches.

The three multi-head / 784 seeds are shown individually. Clip-wise standard deviation and standard error in the original evaluation files describe variation across test clips; they are not variation across independent training seeds. The lowest test score among runs is not a seed-averaged estimate.

### What the ablations compare

- Multi product → pool versus multi pool → product holds the two contrastive paths and the 784 decoder design in place while changing similarity aggregation.
- Mono-only single pool → product versus mono-only single product → pool studies aggregation within the single-path design.
- Mono-only single versus multi changes the stereo auxiliary encoder, second contrastive loss, temperature handling, and visual representation used by the decoder. It is not a pure head-count experiment.
- The earlier aggregation branch's shared-head option still uses mono and stereo encoders and both contrastive losses. It must not be conflated with the later mono-only single-head design.
- Attention pooling was tested with DINOv2 ViT-B/14 with registers. The matched seed-42 average-pooling control scored 0.848919 / 0.131058 and attention scored 0.848168 / 0.131216; the small STFT change does not establish an overall improvement.
- The single-head branch includes scores from code states before its final decoder-conditioning change. Those scores should not automatically be attributed to the branch tip's architecture.

### Metric protocol

The historical evaluator reads predicted and reference binaural WAVs, applies independent stereo peak normalization when enabled, and computes reconstruction distances. Lower STFT and envelope distances are better. These values do not directly measure instrument retrieval, active-source localization, or perceptual spatial quality. Additional CCStereo-compatible metrics are available through evaluate_ccstereo_metrics.py and require explicit control of ground-truth waveforms and normalization.

## Category generalization

Category A contains piano, keyboard, guitar, ukulele, plucked cello, and harp. Category B contains bowed cello, trumpet, and drums. The historical seen definition contains 832/104/104 train/validation/test clips. The later true-unseen definition contains 604/75/104, with only A in train/validation. The test lists match exactly: A has 75 clips and B has 29.

The [copied seen-category CSV](evidence/seen-category-metrics.csv) reproduces the original overall 0.8172569125 STFT / 0.1284322828 envelope result and retains instrument-level values. The true-unseen numbers in the README are four-decimal transcriptions of the completed paired-evaluation project record. Its raw CSV and model outputs remain in the external experiment workspace and are not bundled here.

Both models were reported evaluated against the same 104 clip IDs and identical ground-truth WAVs. On B, true-unseen error increases from 0.7041 to 0.8502 STFT and 0.1149 to 0.1277 envelope. A changes much less. This identifies a remaining generalization gap, without attributing its entire size to category exposure: at the preserved batch policy, seen uses 52 training batches per epoch and true-unseen uses 37. True-unseen validation uses 64 of 75 clips per pass because incomplete batches are dropped; random crops and validation shuffling remain.

## Head-role diagnostics

Checkpoint: densessl_unseen1_dinov3_multi_784_rand_20261001. The split correction above applies to this checkpoint. Three 0.63-second crops at 1.0, 4.5, and 8.0 seconds from each of 104 clips produced 312 observations; no model weights were changed.

Other-clip category retrieval excludes the matching clip and uses mean candidate similarity per category. Semantic audio → video macro accuracy is 90.0%, compared with spatial 15.0%. Within-category instance retrieval gives semantic 43.9% versus spatial 56.1%. A correct instance can be recognized using performer, room, or recording information as well as location, so instance retrieval is not source-localization accuracy.

Original-image spatial scores favor normal binaural over swapped L/R for 94.9% of crops. Flipped-image scores favor swapped binaural for 65.7%. The original report uses clip-grouped bootstrap intervals, which do not capture dependence among clips from the same original recording or training-seed uncertainty. Semantic invariance to L/R swapping is structural because L+R is unchanged; it is not counted as learned disentanglement.

### Coarse position evaluation

A 7-column × 4-row grid was evaluated on 306 eligible crops, excluding 6 where a performer could not be established. References were assigned by AI from original-frame sheets to approximate the performer's upper-body center. They were fixed before prediction computation, but were not official labels or independently human-verified annotations; prior exposure to some model figures also prevents a claim of strict independent blinding.

| Method | Exact cell | Cell or one neighbor |
| --- | ---: | ---: |
| Spatial token votes | 40.2% | 88.9% |
| Semantic token votes | 40.5% | 79.4% |
| Spatial mean cosine | 48.4% | 82.0% |
| Fixed center-cell baseline | 11.4% | 49.7% |
| Uniform random expectation | 3.6% | 28.3% |

Neighbor tolerance includes diagonal cells. It increases chance agreement and must be interpreted alongside the baselines. These are exploratory performer-position results, not validated active-sound-source localization scores.

### Audio-query visualizations

The local study used 11 multi-source scenes and 36 single-instrument audio queries, producing 396 maps. Each query category used the first three eligible single-source test clips and three predefined crops per clip. A scene's frame stayed fixed as the audio query changed. Figures use a common cosine range rather than per-image normalization.

The README includes two scenes chosen after visual review. Guitar/piano and trumpet/guitar queries produce different response patterns, with background responses still present. The piano/drum scene 000172 was retained as a counterexample in the local study. Approximate AI-drawn regions were not treated as validated source-localization ground truth.

Mean-cosine maps average over audio tokens before display. Training scores instead take the best visual patch per audio token and then average. Both are representations of correspondence, rather than cross-attention value mixing or decoder attribution.

## Additional analysis and runtime

### CCStereo patch occlusion

The [copied occlusion summary](evidence/occlusion-summary.csv) and README figure preserve measurements on 000508, 000344, 000734, and 001863. A fixed first 0.00–0.63-second interval and frame 000004 were used for both models. Ninety-eight 32 × 32 patches form a 7 × 14 grid, with each patch masked separately. Both models used seed 6737642008972729775 and the matching historical seen train/validation/test lists.

Signed effects are masked-input STFT error minus unmasked-input STFT error. The same sample uses one shared color scale across models. Inference used FP32, evaluation mode, batch size one, and identical frames without CCStereo's TDSS crop. This is an image-dependence diagnostic, rather than an official full-clip benchmark or a reconstruction of an earlier slide's unknown timestamp.

The selected patch was near the trumpet for both models in 000508. In 000734 and 001863, CCStereo selected performer/instrument regions while Ours selected background. There is no consistent Ours advantage in this four-example analysis. Only the freshly computed Ours/CCStereo figure is included; the inherited M2B slide row was not imported as a new experimental result.

### Runtime, listening, and spatial inspection

The runtime check used an NVIDIA GeForce RTX 5080, one warm-up clip, and three complete clips. It includes file reads, audio/video preparation, windowed generation, reconstruction, and WAV writing, while excluding model loading.

| Pipeline | Median seconds per approximately 10-second clip | Windows per clip |
| --- | ---: | ---: |
| Ours | 6.5481 | 189 |
| CCStereo | 3.4184 | 150 |

These measurements describe the existing pipelines, with different window counts and preprocessing; they do not isolate equal-work model computation. Structured individual timings are in research-evidence.json.

Other completed local work includes generated listening pairs, waveform and spectrogram comparisons, interaural-level and left/right-difference inspection, and selecting moving-performer clips for demos. Large audio/video assets and those local analysis scripts are not part of this documentation commit.

## Reproduction status

The main branch preserves the original model and training/inference code. Supporting files in this documentation update contain existing figures, two compact metric exports, and a provenance summary. No scientific run was repeated for this README. Follow-up source workspaces, exact environments, checkpoints, full per-clip exports, and split definitions should be imported and versioned before claiming end-to-end reproduction from this repository alone.
