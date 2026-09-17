# Image Super-Resolution Using Convolutional Neural Networks (SRCNN)

Bachelor's thesis project — **Zahra Behzad**, Computer Engineering, National University of Skills / Al‑Zahra(s) Technical College, Iran (July 2025).
Supervisor: **Dr. Roghaiyeh Tayefeh Younesi**

This repository contains the full implementation for a study on single-image super-resolution (SISR) based on the **SRCNN** architecture (Dong et al., 2016). It includes the training/evaluation pipeline used to compare multiple architectural variants (depth, Batch Normalization, PReLU, learning-rate scheduling, batch size, and synthetic noise augmentation), and a small Flask web demo that lets a user upload an image and view the super-resolved output alongside PSNR/SSIM scores.

## Abstract

Image Super-Resolution (SR) aims to reconstruct a high-resolution (HR) image from its low-resolution (LR) counterpart, with applications in medical imaging, satellite photography, surveillance, and emerging fields such as autonomous vehicles and augmented reality. This project implements and evaluates several variants of a CNN-based model built on the SRCNN architecture using PyTorch, trained on Google Colab/Kaggle with GPU acceleration. Experiments vary the number of layers, the use of Batch Normalization and PReLU activations, the learning-rate scheduler, and the batch size, while also injecting synthetic noise (Gaussian and Salt & Pepper) during preprocessing to test robustness. Model quality is measured with **PSNR** and **SSIM**. As a practical deliverable, a Flask web app allows a user to upload an image, run the model, and see the reconstructed image with its evaluation scores.

## Key findings

| Configuration | Layers | BatchNorm | PReLU | Batch size | Scheduler | PSNR (dB) | SSIM |
|---|---|---|---|---|---|---|---|
| Base SRCNN | 3 | ✖ | ✖ | default | ✖ | 32.36 | 0.9083 |
| + Gaussian noise | 3 | ✖ | ✖ | default | ✖ | 32.36 | 0.9084 |
| + Salt & Pepper noise | 3 | ✖ | ✖ | default | ✖ | 32.66 | 0.9128 |
| 9 layers | 9 | ✖ | ✖ | 16 | ✖ | 33.32 | 0.9191 |
| 10 layers | 10 | ✖ | ✖ | 16 | ✖ | 32.59 | 0.9079 |
| 10 layers + BatchNorm | 10 | ✔ | ✖ | 16 | ✖ | 27.27 | 0.8024 |
| **11 layers (best)** | **11** | **✖** | **✖** | **16** | ✖ | **33.61** | **0.9255** |
| 11 layers + BatchNorm | 11 | ✔ | ✖ | 16 | ✖ | 26.17 | 0.7871 |
| 11 layers + Scheduler | 11 | ✖ | ✖ | 16 | ✔ | 32.55 | 0.9101 |

*(abridged — see the thesis PDF, Chapter 4, for the full ablation table of ~15 configurations)*

Overall conclusions from the study:

- The best result (**PSNR = 33.61 dB, SSIM = 0.9255**) came from an 11-layer SRCNN **without** Batch Normalization, batch size 16, trained with Salt & Pepper noise augmentation.
- **Salt & Pepper noise** augmentation consistently improved generalization; **Gaussian noise** had negligible effect.
- **Batch Normalization hurt performance** in this setting, especially in deeper networks (10–11 layers) — the opposite of the common expectation that BatchNorm is generally beneficial. Likely cause: over-normalization erasing fine, valuable image detail when combined with noisy data and deep stacks.
- Increasing depth helped up to a point; beyond a certain depth, gains plateaued or reversed.
- A learning-rate scheduler stabilized training (fewer loss oscillations) but did not by itself improve PSNR/SSIM.
- A smaller batch size (16) generally outperformed larger ones (32/64).

## Repository structure

```
.
├── SRCNN-code/                     # Core research code (training / evaluation pipeline)
│   ├── config.py                  # Central configuration: paths, hyperparameters, mode (train/test)
│   ├── model.py                   # SRCNN architecture (feature extraction, mapping, extra, reconstruction blocks)
│   ├── dataset.py                 # Dataset classes + CPU/CUDA prefetchers for fast data loading
│   ├── imgproc.py                 # Image utilities: color conversion (YCbCr), resize, crop, noise injection, tensor <-> image
│   ├── image_quality_assessment.py# PSNR and SSIM metric implementations
│   ├── train.py                   # Training loop (SGD, MSE loss, mixed precision, TensorBoard logging, checkpointing)
│   ├── test.py                    # Batch evaluation on a test set + LR/SR/HR comparison plots
│   ├── inference.py                # Run the trained model on a single image
│   ├── scripts/
│   │   ├── prepare_dataset.py     # Slice raw images into fixed-size training patches (sliding window)
│   │   ├── split_train_valid_dataset.py # Randomly split patches into train/validation sets
│   │   └── run.py                 # Convenience script chaining the two steps above (T91 dataset)
│   ├── data/                       # Sample datasets (Set5 for testing, T91 for training patches)
│   ├── requirements.txt
│   └── results/ , samples/        # Output folders for checkpoints, logs, and generated images (created at runtime)
│
└── visualization/                  # Flask web demo
    ├── app.py                     # Flask app: loads the trained model and serves an upload → enhance → display flow
    ├── imgproc.py                 # Color-space helper functions used by the demo
    ├── templates/index.html       # Single-page UI (Bootstrap) for uploading an image and viewing PSNR/SSIM
    ├── weights/model.pth.tar      # Pretrained SRCNN weights used by the demo
    └── requirements.txt
```

## Model architecture

The network follows the SRCNN idea (patch extraction → non-linear mapping → reconstruction) but was extended for this study into a deeper variant with an extra intermediate block:

1. **Feature extraction** — 3× Conv2d (9×9, then 3×3) + ReLU, output channels: 64
2. **Mapping** — 3× Conv2d (5×5, then 3×3) + ReLU, output channels: 32
3. **Extra block** (added in the deeper variants) — 3× Conv2d (3×3) + ReLU, output channels: 16
4. **Reconstruction** — 2× Conv2d (3×3 then 5×5), output channels: 1 (single-channel luminance)

The model operates on the **Y (luma) channel** in YCbCr color space; Cb/Cr channels are carried through unchanged and merged back after inference, since the human eye is most sensitive to luminance detail.

Different experiment branches (see the thesis for full details) also tested:
- Batch Normalization after each convolution
- PReLU instead of ReLU
- A learning-rate scheduler
- Batch sizes of 16 / 32 / 64
- Synthetic Gaussian and Salt & Pepper noise injected into training patches

## Datasets

- **Training / validation:** [T91](https://www.kaggle.com/datasets) dataset, split into 33×33 patches with a sliding window (`scripts/prepare_dataset.py`), then split 90/10 into train/validation (`scripts/split_train_valid_dataset.py`). In the original experiments this was uploaded to Kaggle (`/kaggle/input/srcnn-data/SRCNN/...`) — adjust `config.py` paths to match your own environment.
- **Testing:** [Set5](http://people.rennes.inria.fr/Aline.Roumy/results/SR_BMVC12.html) standard benchmark, included in `SRCNN-code/data/Set5/GTmod12`.

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>/SRCNN-code
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Requirements: `torch`, `torchvision`, `opencv-python`, `numpy`, `tqdm`, `natsort`, `matplotlib`, `Pillow`, `scipy`.

A CUDA-capable GPU is recommended for training (the code defaults to `torch.device("cuda", 0)`); for CPU-only use, edit `config.py`.

## Usage

### 1. Prepare the dataset

Update the paths inside `scripts/run.py` (or run the two scripts directly) to point at your raw image folder, then:

```bash
cd SRCNN-code/scripts
python run.py
```

This crops raw images into fixed-size patches and splits them into train/validation folders.

### 2. Configure

Edit `SRCNN-code/config.py`:
- Set `mode = "train"` or `mode = "test"`
- Set `train_image_dir` / `valid_image_dir` / `test_lr_image_dir` / `test_hr_image_dir` to your data paths
- Set `upscale_factor`, `image_size`, `batch_size`, `epochs`, optimizer parameters
- Toggle `salt_and_pepper_noise` / `gaussian_noise` to reproduce the noise-augmentation experiments

### 3. Train

```bash
cd SRCNN-code
python train.py
```

Checkpoints are saved per epoch, with the best (by PSNR/SSIM) and final weights copied out separately. Training/validation curves are logged to TensorBoard (`samples/logs/<exp_name>`).

### 4. Evaluate on a test set

```bash
python test.py
```

Computes average PSNR/SSIM over the test set (default: Set5) and saves LR/SR/HR side-by-side comparison images.

### 5. Run inference on a single image

```bash
python inference.py \
  --inputs_path path/to/low_res.png \
  --output_path path/to/output_sr.png \
  --weights_path path/to/best.pth.tar
```

## Web demo (Flask)

A minimal web UI lets you upload an image and see the super-resolved result with PSNR/SSIM computed against the model's own reconstruction.

```bash
cd visualization
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in a browser, upload a `.jpg`/`.jpeg`/`.png` image, and click **Enhance Image**.

**How it works:**
1. The user uploads an image via the HTML form.
2. The image is read and preprocessed (converted to YCbCr, Y channel extracted).
3. The pretrained SRCNN model (`weights/model.pth.tar`) generates the super-resolved Y channel.
4. PSNR and SSIM are computed for the reconstruction.
5. The enhanced image and its scores are displayed alongside the original.

> Note: `visualization/requirements.txt` includes some extra packages (`tensorflow`, `keras`, `tensorflow_hub`) that are not used by `app.py` in its current form — feel free to trim it down if you only need the Flask/PyTorch demo path.

## Evaluation metrics

- **PSNR (Peak Signal-to-Noise Ratio)** — pixel-level fidelity between the reconstructed and reference image (range used here: 0–100 dB).
- **SSIM (Structural Similarity Index)** — perceptual similarity based on luminance, contrast, and structure (range: 0–1).

Both are implemented in `image_quality_assessment.py` and used consistently across training validation, testing, and the web demo.

## Suggested future work

(As noted in the thesis conclusions)

- Compare against more advanced deep SR architectures: **VDSR**, **EDSR**, **RCAN**.
- Use adaptive/automatic noise and degradation augmentation (varied noise types/levels) instead of the fixed Salt & Pepper parameters used here.
- Add perceptual metrics such as **LPIPS** to complement PSNR/SSIM.

## References

1. C. Dong, C. C. Loy, K. He, and X. Tang, "Image Super-Resolution Using Deep Convolutional Networks," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 38, no. 2, pp. 295–307, Feb. 2016.
2. J. Kim, J. K. Lee, and K. M. Lee, "Accurate Image Super-Resolution Using Very Deep Convolutional Networks," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, Las Vegas, NV, USA, 2016, pp. 1646–1654.

## Citation

If you use this code, please cite the underlying thesis:

```
Z. Behzad, "Image Super-Resolution Using Convolutional Networks," B.Sc. thesis,
National University of Skills, Al-Zahra(s) Technical College, Iran, July 2025.
Supervisor: R. Tayefeh Younesi.
```

## License

No license has been specified yet. Consider adding one (e.g., MIT) if you want others to freely reuse this code — see [choosealicense.com](https://choosealicense.com/).

## Acknowledgements

Thanks to my supervisor, Dr. Roghaiyeh Tayefeh Younesi, and the faculty at the National University of Skills for their guidance throughout this project.
