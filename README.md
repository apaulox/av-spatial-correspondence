# AV Spatial Correspondence -Graduation project

### Binaural Audio Generation via Multi-Head Aggregation

Learn semantic and spatial audio–visual correspondence from video and audio, and use the learned spatial representation to generate binaural audio from mono input.

This branch contains the final DINOv3 multi-head model and the code required for training, inference, and evaluation. Selected visual analyses are included below. Earlier experiment code, detailed research records, and original logs are preserved on [the archive branch](https://github.com/apaulox/av-spatial-correspondence/tree/archive/pre-repro-cleanup-20261226), along with the previous research overview.

## Architecture

The diagram describes the **DINOv3 multi-head / 784-conditioning configuration** implemented on `main`. The shell scripts select DINOv3 by default; DINOv2 remains an optional backbone.

```mermaid
flowchart TD
    V["Video frame: 224 × 448"] --> B["Frozen DINOv3 ViT-B/16"]
    B --> P["Trainable shared visual projection: 768 channels"]
    P --> VS["Semantic slice: 384 channels"]
    P --> VP["Spatial slice: 384 channels"]
    VS --> HS["Semantic visual projection"]
    VP --> HP["Spatial visual projection"]
    M["Mono complex STFT: L + R"] --> E["Mono audio encoder"]
    E --> AS["Semantic audio projection"]
    T["Target stereo: training auxiliary path"] --> C["Left/right magnitudes and interaural phase cues"]
    C --> SE["Spatial audio encoder and projection"]
    HS --> LS["Semantic dense correspondence / InfoNCE"]
    AS --> LS
    HP --> LP["Spatial dense correspondence / InfoNCE"]
    SE --> LP
    VP --> VC["Pool to 7 × 14; project to 8 channels; flatten to 784"]
    VC --> U["U-Net decoder with visual/audio concatenation"]
    E --> U
    U --> D["Complex mask → predicted L − R"]
    D --> O["Recover left and right audio with L + R"]
    M --> O
```

### Representation and supervision

- **Visual:** DINOv3 supplies a native `768 × 14 × 28` patch map. A trainable shared projection precedes two 384-channel slices and their independent contrastive projections.
- **Semantic audio:** the complex STFT of `L + R` enters the mono encoder and a 384-channel semantic projection.
- **Spatial audio:** `|L|`, `|R|`, `cos(IPD)`, and `sin(IPD)` enter a separate encoder and spatial projection. This is an auxiliary training path; the generated mask uses the mono encoder and visual conditioning.
- **Pair selection:** semantic positives are matched audio/video clips within the batch. Spatial comparisons use an anchor and additional same-category clips. These are clip-level pairings, rather than annotations of different people inside one frame.

For token-normalized features, dense aggregation computes:

$$
S_{ij}=\frac{1}{Q}\sum_{q=1}^{Q}\max_{p}\langle v_{i,p},a_{j,q}\rangle.
$$

This is **product → pool**: compare all visual/audio tokens, take the best visual patch for each audio token, then average. The **pool → product** ablation first summarizes each modality and then takes a vector dot product.

The multi-head objective combines complex difference-spectrogram MSE with semantic and spatial InfoNCE losses. The decoder receives the **spatial visual slice before its contrastive projection**: `384 × 14 × 28 → 384 × 7 × 14 → 8 × 7 × 14 → 784`. Concatenating that vector with the 512-channel mono bottleneck gives 1,296 decoder input channels. The predicted difference and the mono sum recover the two channels: `L̂ = (M + D̂) / 2`, `R̂ = (M − D̂) / 2`.

Implementation: [networks](models/networks.py), [contrastive criterion](models/criterion.py), [forward path](models/audioVisual_model.py).

## Final recorded result

| Model | STFT L2 ↓ | Average Envelope Distance ↓ |
| --- | ---: | ---: |
| DINOv3 ViT-B/16, multi-head, 784-dimensional decoder conditioning | 0.817257 | 0.128432 |

The selected run used seed `6737642008972729775`, trained for 1,000 epochs, and evaluated 104 test clips with `normalization=True`. The best validation checkpoint was at epoch 908. See [the final evaluation record](evaluation_final.txt). This is the lowest recorded STFT run of the three archived seeds, not their average; it is not a new evaluation.

**Split provenance:** `splits/seen1.json` is a byte-identical rename of the historical `splits/unseen1.json` in the archived commit (832 train / 104 validation / 104 test). Despite the former filename, it is a seen-category split, not evidence of category-unseen generalization. True-unseen follow-up experiments are retained in the archive; their full analysis/training scripts and split are not included here.

## Visual analysis

### What do the semantic and spatial heads learn?

A frozen-checkpoint audit evaluated **104 clips × 3 audio crops = 312 observations**. The semantic head is stronger at cross-clip instrument-category retrieval; the spatial head is stronger at selecting the exact clip among candidates of the same category.

| Diagnostic | Semantic | Spatial |
| --- | ---: | ---: |
| Other-clip instrument-category retrieval, audio → video macro accuracy | 90.0% | 15.0% |
| Exact-clip retrieval within the same category, audio → video top-1 | 43.9% | 56.1% |
| Exact reference cell, exploratory 7 × 4 position grid | 40.5% | 40.2% |
| Reference cell or one neighboring cell, same grid | 79.4% | 88.9% |

![Semantic and spatial retrieval patterns](docs/assets/head-retrieval.png)

The grid evaluation uses **306 eligible crops and AI-assigned coarse performer references**, rather than official or independently human-verified source annotations. The spatial advantage appears with neighboring-cell tolerance; exact-cell accuracy is similar. Same-category retrieval is also not a localization metric.

Spatial correspondence preferred original binaural audio over L/R-swapped audio for **94.9%** of original-image crops. After flipping the image, swapped audio was preferred for **65.7%**. Together, these interventions support some directional correspondence, with clear failures. They do not prove complete semantic/spatial disentanglement.

### Change the audio query, keep the image fixed

![Fixed multi-instrument frames with different single-instrument audio queries](docs/assets/semantic-audio-queries.png)

These existing examples compare semantic mean-cosine maps for guitar/piano and trumpet/guitar queries. Audio queries were fixed before inference; the illustrated scenes were selected afterward for explanation. Responses shift toward different instrument/performer regions, while background responses remain visible. The full local study covered **11 scenes, 36 queries, and 396 maps**.

The displayed mean-cosine heatmap and the training objective's HW-max selection measure different things. A projection-head heatmap also differs from the decoder's causal dependence on image content.

<details>
<summary><strong>Decoder dependence: Ours versus CCStereo patch occlusion</strong></summary>

![All 98 image-patch effects on reconstruction error](docs/assets/ccstereo-patch-occlusion.png)

Four test examples were evaluated over the same first 0.63-second interval. Each of 98 image patches was occluded in turn; color shows `masked STFT error − original STFT error`, with a shared scale for the two models within each example. Both checkpoints used the same historical seen split and seed.

This analysis did **not** consistently reproduce an Ours advantage: both models selected the trumpet region in `000508`, while CCStereo selected performer/instrument regions in `000734` and `001863` where Ours selected background. Occlusion sensitivity measures reconstruction dependence, not ground-truth localization accuracy or an official full-clip benchmark.

</details>

### Other completed analyses

Listening comparisons, waveform/spectrogram inspection, left/right-difference diagnostics, moving-performer demo selection, additional CCStereo-compatible metrics, and end-to-end inference timing extend the reconstruction study. A three-clip RTX 5080 timing check recorded median pipeline times of **6.55 s for Ours** and **3.42 s for CCStereo**, excluding model loading. Their window counts differ, so these are measurements of the existing pipelines rather than equal-work model-speed estimates. [Protocol and evidence](https://github.com/apaulox/av-spatial-correspondence/blob/archive/pre-repro-cleanup-20261226/docs/research-records.md#additional-analysis-and-runtime)


## Reproduction

### 1. Environment and assets

Python 3.10 was used in the historical environment. Install compatible CUDA-enabled PyTorch and torchvision following the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then:

```bash
git clone https://github.com/apaulox/av-spatial-correspondence.git
cd av-spatial-correspondence
conda create -n densessl python=3.10 -y
conda activate densessl
# Install PyTorch and torchvision for your CUDA environment first.
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/dinov3.git ../dinov3
git -C ../dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
```

The DINOv3 source revision above was recorded in the historical backbone notes. The original environment's exact package versions were not archived here.

Request the official ViT-B/16 LVD-1689M weights from [Meta](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/). Paste the authorized URL when prompted:

```bash
bash setup_dinov3_weights.sh
```

Prepare FAIR-Play stereo audio and frames:

```text
FAIR-Play/
├── audios/
│   └── 000001.wav
└── frames/
    └── 000001/
        ├── 000001.png
        └── ...
```

Use 16 kHz audio, 10 fps frames, and the original clip IDs. Training uses random 0.63-second crops and 224 × 448 images. The dataset, pretrained weights, and trained checkpoints are not included.

The default layout places FAIR-Play, dinov3, and dinov3_weights next to the cloned repository. For another layout, set absolute paths before running:

```bash
export FAIRPLAY_AUDIO_DIR=/path/to/FAIR-Play/audios
export FAIRPLAY_FRAME_DIR=/path/to/FAIR-Play/frames
export DINOV3_REPO=/path/to/dinov3
export DINOV3_WEIGHTS=/path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

### 2. Train

```bash
bash train.sh final dinov3_vitb16 6737642008972729775
```

The script preserves the original final hyperparameters: batch size 16 plus five category-aware spatial samples, 1,000 epochs, visual LR 2.5e-5, audio LR 2.5e-4, both contrastive normalization flags, and validation every 100 iterations. Checkpoints are stored under `checkpoints/final/mono2binaural/`. Resume uses the recorded seed and saved RNG state. Use a new experiment name for architecture or split changes.

### 3. Inference and evaluation

```bash
bash test.sh final dinov3_vitb16
bash evaluate.sh final
```

Inference uses `visual_best.pth` and `audio_best.pth`, producing stereo WAV files under `outputs/final/` with a 0.05-second sliding-window hop. The historical evaluator applies independent stereo peak normalization and reports STFT and envelope distances. Both scores are lower-is-better; neither directly measures perceptual localization or head disentanglement.

Exact numerical reproduction is not guaranteed across hardware and package versions. The old decoder checkpoints are incompatible with this architecture. Validation resamples crops and drops incomplete batches.

## Repository map

| Path | Purpose |
| --- | --- |
| `models/` | Visual and audio encoders, contrastive losses, decoder |
| `data/`, `splits/seen1.json` | Dataset, category-aware sampling, final split |
| `options/`, `util/` | Configuration and utilities |
| `train.py`, `train.sh` | Training, validation, checkpointing, seeds |
| `demo.py`, `demo_batch.py`, `test.sh` | Single-clip and batch inference |
| `evaluate.py`, `evaluate.sh` | Reconstruction evaluation |
| `evaluate_ccstereo_metrics.py` | Optional additional comparison metrics |
| `setup_dinov3_weights.sh`, `requirements.txt` | Environment and pretrained assets |
| `evaluation_final.txt` | Selected final run only |
| `docs/assets/` | Research figures displayed in this README |

Historical branches and full research records are available from the [archive](https://github.com/apaulox/av-spatial-correspondence/tree/archive/pre-repro-cleanup-20261226). Generated logs, checkpoints, and audio outputs are excluded by `.gitignore`.

## Acknowledgments and provenance

Based on the DenseSSL research history in [research-bridge-test](https://github.com/apaulox/research-bridge-test). Related methods and resources: [2.5D Visual Sound / FAIR-Play](https://github.com/facebookresearch/2.5D-Visual-Sound), [DenseAV](https://github.com/mhamilton723/DenseAV), [DINOv2](https://github.com/facebookresearch/dinov2), [DINOv3](https://github.com/facebookresearch/dinov3), and [CCStereo](https://github.com/SonyResearch/CCStereo).

Original authorship and copyright headers are retained. Several inherited headers refer to a root LICENSE that is absent in the historical snapshot; no new blanket license is assigned. Cite the repository and exact commit, and credit upstream work separately.
