# AV Spatial Correspondence

### Binaural Audio Generation via Multi-Head Aggregation

Research on learning **what is sounding** and **where it is sounding** from audio and video, then using visual information to reconstruct binaural audio from a mono signal.

The project combines frozen DINO visual features, separate semantic/spatial audio–visual contrastive heads, and a visually conditioned U-Net. It brings together the DenseSSL implementation, backbone and aggregation experiments, decoder variants, category-generalization studies, and analyses of what the learned heads actually represent.

[Research overview](#research-overview) · [Architecture](#architecture) · [Results](#results) · [Visual analysis](#visual-analysis) · [Experiment branches](#experiment-branches) · [Setup](#setup-and-execution) · [Detailed research record](docs/research-records.md)

## Research overview

**Question:** Can separate semantic and spatial correspondence objectives produce complementary representations that help visually guided mono-to-binaural generation?

The semantic path pairs video with mono audio to study instrument-related correspondence. The spatial path pairs video with binaural cues and uses same-category clips as harder alternatives. Reconstruction connects those representations to the generation task. The head names describe their intended roles; their independence and usefulness are questions tested by the experiments.

| Area | Work carried out |
| --- | --- |
| Visual representation | Frozen DINOv2 ViT-B/14 with registers and DINOv3 ViT-B/16 backbone experiments |
| Semantic/spatial learning | Separate visual and audio projections, dense token correspondence, symmetric InfoNCE, and category-aware spatial sampling |
| Aggregation | Product → pool versus pool → product; shared-projection and mono-only single-head variants |
| Decoder conditioning | Native DINOv3 patch maps and a 784-dimensional visual conditioning vector |
| Reconstruction evaluation | STFT and envelope distances, mono-duplication reference, CCStereo comparisons, and additional evaluation metrics |
| Generalization | Audit of the historical split names, followed by a true category-unseen experiment and per-instrument evaluation |
| Interpretation and demos | Head retrieval, L/R-swap and image-flip interventions, audio-query heatmaps, coarse position evaluation, patch occlusion, listening examples, and runtime measurements |

The preserved branches contain the earlier implementation history. This README and the [research record](docs/research-records.md) also summarize later local experiments; those follow-up training and analysis scripts are not all present in these branches.

## Architecture

The diagram describes the **DINOv3 multi-head / 784-conditioning configuration** implemented on `main`. DINOv2 remains an available backbone and the shell scripts' default, so DINOv3 must be selected explicitly.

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

See [model implementation](models/networks.py), [training objectives](models/criterion.py), [forward path](models/audioVisual_model.py), and [784-decoder notes](OURS_DINOV3_784_DECODER.md). The older [backbone-ablation note](DINOV3_ABLATION.md) describes an earlier interpolation-based path; the current DINOv3 path keeps its native map.

## Results

### Read the split labels first

**The historical `unseen1` name was misleading.** The `splits/unseen1.json` preserved in this Git snapshot contains **832 training / 104 validation / 104 test clips** and exactly matches the split later identified as `seen1`. The familiar `0.817257` STFT result is a **seen-category** result. It should not be presented as evidence of category-unseen generalization.

The later true-unseen experiment uses **604 training / 75 validation clips from Category A**, with the same **104 test clips: 75 A and 29 B**. Split counts and content hashes are retained in the [evidence record](docs/research-evidence.json).

### Aggregation and head ablations

Recorded 104-clip evaluation means with `normalization=True`; lower is better. These runs share seed `6737642008972729775` and were recorded under the historical split naming above.

| Configuration | Contrastive paths | Similarity order | STFT ↓ | Envelope ↓ |
| --- | --- | --- | ---: | ---: |
| Multi-head / 784 decoder | Semantic + spatial | Product → pool | 0.817257 | 0.128432 |
| Multi-head / 784 decoder | Semantic + spatial | Pool → product | 0.830878 | 0.129352 |
| Mono-only single-head / 784 decoder | Image–mono | Pool → product | 0.831159 | 0.129419 |
| Mono-only single-head / 784 decoder | Image–mono | Product → pool | 0.832363 | 0.130012 |

The multi-head product → pool run has the lowest recorded errors in this four-run comparison. Single versus multi also changes the spatial encoder/loss and decoder feature source, so this table does not isolate head count alone. The earlier shared-projection aggregation experiment retains **both** contrastive losses and is a different variant from mono-only single-head.

[Full experiment table, backbone studies, attention pooling, seeds, and checkpoint caveats](docs/research-records.md#reconstruction-and-ablation-records)

### Seen versus true-unseen follow-up

Recorded paired evaluation on the same test clips and ground-truth WAVs. Values below are rounded project records; the raw true-unseen metric export remains in the external experiment workspace.

| Test group | Metric ↓ | Seen model: trained on A+B | True-unseen model: trained on A |
| --- | --- | ---: | ---: |
| Category A: 75 clips | STFT | 0.8610 | 0.8667 |
| Category A: 75 clips | Envelope | 0.1336 | 0.1343 |
| Category B: 29 clips | STFT | 0.7041 | 0.8502 |
| Category B: 29 clips | Envelope | 0.1149 | 0.1277 |

The B-category gap remains: about **+0.1461 STFT** and **+0.0128 envelope error**. This experiment identifies an unresolved generalization problem. Training-set size and update count also differ, and this is one seed. It does not establish that head separation solves unseen-instrument generalization.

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

Listening comparisons, waveform/spectrogram inspection, left/right-difference diagnostics, moving-performer demo selection, additional CCStereo-compatible metrics, and end-to-end inference timing extend the reconstruction study. A three-clip RTX 5080 timing check recorded median pipeline times of **6.55 s for Ours** and **3.42 s for CCStereo**, excluding model loading. Their window counts differ, so these are measurements of the existing pipelines rather than equal-work model-speed estimates. [Protocol and evidence](docs/research-records.md#additional-analysis-and-runtime)

## Experiment branches

Each branch preserves a different stage of the work. The later 2 × 2 ablation and interpretation studies above extend this history; their complete local workspaces have not been imported as new code branches.

| Branch | Research stage |
| --- | --- |
| [`main`](https://github.com/apaulox/av-spatial-correspondence/tree/main) | Multi-head implementation, native-map / 784 decoder, and CCStereo-compatible evaluation |
| [`history/import`](https://github.com/apaulox/av-spatial-correspondence/tree/history/import) | Initial DenseSSL code and visualization history |
| [`history/baseline`](https://github.com/apaulox/av-spatial-correspondence/tree/history/baseline) | DINOv2-register and DINOv3 backbone baselines |
| [`experiments/attention-pooling`](https://github.com/apaulox/av-spatial-correspondence/tree/experiments/attention-pooling) | Semantic attention-pooling study and experiment-artifact workflow |
| [`experiments/head-aggregation`](https://github.com/apaulox/av-spatial-correspondence/tree/experiments/head-aggregation) | Shared-head projections and aggregation-order ablations |
| [`experiments/single-head-2p5d`](https://github.com/apaulox/av-spatial-correspondence/tree/experiments/single-head-2p5d) | Image–mono single InfoNCE and a 2.5D-style 784 visual decoder path |

## Setup and execution

### Environment and assets

The historical project environment uses Python 3.10, PyTorch/torchvision compatible with the target hardware, and the packages in [requirements.txt](requirements.txt). TensorBoard and Matplotlib are also used by training and visualization. Select the PyTorch build using the [official installation guide](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/apaulox/av-spatial-correspondence.git
cd av-spatial-correspondence
conda create -n densessl python=3.10 -y
conda activate densessl
# Install the appropriate PyTorch and torchvision builds first.
python -m pip install -r requirements.txt tensorboard matplotlib
```

Prepare FAIR-Play binaural WAVs and corresponding frames separately:

```text
FAIR-Play/
├── audios/
│   └── 000001.wav
└── frames/
    └── 000001/
        ├── 000001.png
        └── ...
```

The loader uses 16 kHz audio, random 0.63-second crops, complex STFTs (`n_fft=512`, `hop=160`, `win=400`), and 224 × 448 frames selected from a 10 fps sequence. DINOv3 needs a local source checkout and authorized pretrained weights. Dataset audio, backbone weights, trained checkpoints, and generated listening demos are separate assets.

### Run the preserved multi-head configuration

First adapt the project/Conda paths in [train.sh](train.sh), [test.sh](test.sh), and [evaluate.sh](evaluate.sh), and the data/backbone paths in [options/base_options.py](options/base_options.py). Verify the **contents** of the chosen split; the preserved script's `unseen1.json` path selects the historical seen list described above.

```bash
bash train.sh EXPERIMENT_NAME dinov3_vitb16 42
bash test.sh EXPERIMENT_NAME dinov3_vitb16
bash evaluate.sh EXPERIMENT_NAME
```

Use a fresh experiment name when changing architecture or split, and pair checkpoints with the code that produced them. The 784 decoder and older visual-conditioning checkpoints are incompatible. Best-checkpoint selection uses validation reconstruction MSE; validation resamples crops and drops incomplete batches. The original [vis_hwmax.py](vis_hwmax.py) provides an earlier visualization entry point; the follow-up figures above were produced by later local analysis scripts.

### Repository map

| Location | Purpose |
| --- | --- |
| `models/` | Frozen visual adapter, trainable heads, audio encoders, decoder, and contrastive criteria |
| `data/`, `splits/` | Audio/video loading, category-aware sampling, and historical split definitions |
| `train.py`, `train.sh` | Training, validation, checkpointing, seed and RNG-state handling |
| `demo_batch.py`, `test.sh` | Sliding-window generation and binaural WAV reconstruction |
| `evaluate.py`, `evaluate_ccstereo_metrics.py` | Historical reconstruction metrics and additional comparison metrics |
| `evaluation_*.txt` | Preserved evaluation output; experiment names require the split correction above |
| `docs/research-records.md`, `docs/research-evidence.json` | Overall work index, result provenance, protocols, and limitations |
| `docs/assets/` | Existing research figures used in this overview |

## Current conclusions and next steps

The experiments document complementary semantic/category and spatial/instance behavior and a promising multi-head aggregation configuration in the recorded reconstruction runs. They also expose background dependence, coarse localization errors, and a remaining unseen-category gap.

Next priorities are matched-compute multi-seed comparisons on the validated split, independently checked active-source annotations, cross-head instrument/location probes, and importing the follow-up evaluation scripts with complete checkpoint and split provenance.

## Acknowledgments and provenance

This repository preserves the DenseSSL research history originally maintained in [research-bridge-test](https://github.com/apaulox/research-bridge-test). Relevant foundations and comparison implementations include [2.5D Visual Sound / FAIR-Play](https://github.com/facebookresearch/2.5D-Visual-Sound), [DenseAV](https://github.com/mhamilton723/DenseAV), [DINOv2](https://github.com/facebookresearch/dinov2), [DINOv3](https://github.com/facebookresearch/dinov3), and [CCStereo](https://github.com/SonyResearch/CCStereo).

Original authorship and copyright headers are retained. Several inherited headers refer to a root `LICENSE` that is absent from this snapshot; no new blanket license is assigned here. Cite the repository and exact commit for this work, and credit the upstream methods and datasets separately.
