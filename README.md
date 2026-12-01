# ChromaFormer: image colorization with a Transformer built from scratch

**CS495 Machine Learning, final project, MedTech.** Ahmed Ridha Melayah

ChromaFormer colorizes black-and-white photos with a Transformer encoder-decoder written entirely from
first principles in PyTorch: no pretrained weights, no HuggingFace, no torchvision model zoo. It ships as
a Tkinter GUI and a CLI. Two smaller Transformers, also trained from scratch, describe the result.

<p align="center">
  <img src="docs/figures/example_input_bw.png" width="35%" alt="Black-and-white input">
  &nbsp;→&nbsp;
  <img src="docs/figures/example_output_colorized.png" width="35%" alt="ChromaFormer output">
</p>

📄 **Full report (18 pages):** [docs/ChromaFormer_Report.pdf](docs/ChromaFormer_Report.pdf) ·
**Proposal:** [docs/ChromaFormer_Proposal.pdf](docs/ChromaFormer_Proposal.pdf)

## How it works

- **Self-supervised in CIE Lab.** Every color photo is its own label: the L (lightness) channel is the input
  and the ab (color) channels are the target, so no manual labelling is needed. Data: Kaggle
  [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
  (natural scenes), class labels unused.
- **Encoder.** The 128×128 L channel is cut into 64 patches of 16×16, embedded into 192-d tokens with
  positional encoding, and passed through 6 layers of hand-written multi-head self-attention.
- **Decoder.** DETR-style parallel decoding: learnable patch queries self-attend and cross-attend to the
  encoder output over 4 layers, then are projected back to per-pixel ab values. No autoregression, so a
  whole image is predicted in one pass.
- **Inference.** The color is predicted at 128×128, seams between patches are cleaned up, the ab map is
  upscaled, and it is recombined with the original full-resolution L channel so detail is preserved.

## Results

| version | loss | epochs | images | parameters | final loss (train / val) |
|---|---|---|---|---|---|
| first attempt | k-means color-bin classification | 60 | ≈3,024 | 8.29 M | 2.500 / 2.699 |
| **shipped** | **Huber regression (δ = 0.1)** | **100** | **≈3,024** | **5.23 M** | **0.0016 / 0.0028** |
| bias fix | Huber regression, rebalanced data | 80 | ≈4,272 | 5.23 M | 0.0027 / 0.0034 |

- **Classification collapsed, regression did not.** The color-bin model kept predicting one unrealistic
  color for the whole image (mode collapse). Switching to Huber regression on ab trained smoothly, with
  train and validation loss falling together.
- **Green bias.** Foliage came out an unnatural warm tone. I traced it to a batch of forest photos with
  their own color cast, added about 1,250 better-balanced green images and retrained from scratch.
- Everything ran on an ordinary CPU. A larger configuration (224×224, 384-d, 12/6 layers) was designed
  for GPU hardware but not trained.

## Auxiliary Transformers

| model | task | parameters | result |
|---|---|---|---|
| `ImageCaptionTransformer` | autoregressive caption of the colorized image's colors and composition | 1.97 M | train loss 0.0005, val 0.42: memorizes its formulaic captions |
| `ObjectClassifier` | subject from L channel only (elephant, dog, cat, horse, bird, person, none) | 0.84 M | **92 % validation accuracy** on 2,175 photos |

The classifier reads only lightness, so a colorization mistake cannot change its answer. The GUI's
"Describe colorized result" combines both outputs into one sentence.

## Stack

Python · PyTorch · NumPy · OpenCV (Lab conversion, resizing) · Tkinter

## Code

| file | contents |
|---|---|
| [`src/model.py`](src/model.py) | patch embedding, sinusoidal positions, multi-head self- and cross-attention, encoder/decoder blocks, colorization head, `TransformerColorizer` |
| [`src/data.py`](src/data.py) | RGB ↔ Lab conversion and scaling, self-supervised dataset with horizontal flips, soft color-bin labels |
| [`src/losses.py`](src/losses.py) | Huber regression loss, weighted color-bin cross-entropy, confidence loss |
| [`src/train.py`](src/train.py) | AdamW training loop, 90/10 train/validation split, checkpointing |
| [`src/infer.py`](src/infer.py) | full-resolution colorization, edge-aware seam smoothing, saturation boost |
| [`src/config.py`](src/config.py) | the trained 128 px configuration and the larger 224 px one |

```bash
pip install -r requirements.txt
python -m src.train --data data/sample_subset --epochs 100     # any folder of color photos
python -m src.infer old_photo.jpg --out result.png --saturation 1.3
```

The model has 5,228,864 parameters (8,292,160 in color-bin mode, `ModelConfig(mode="classification")`).
