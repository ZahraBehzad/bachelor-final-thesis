# Image Super-Resolution Using Convolutional Neural Networks (SRCNN)

Bachelor’s thesis project: **Zahra Behzad**, Computer Engineering, National University of Skills / Al-Zahra(s) Technical College, Iran (July 2025).
Supervisor: **Dr. Roghaiyeh Tayefeh Younesi**

<<<<<<< HEAD
This repository contains a study on single-image super-resolution (SISR) based on the **SRCNN** architecture (Dong et al.). It includes the training and evaluation code of the best model, its trained weights, a Flask web demo, the [thesis](thesis/Zahra-Behzad-Thesis-EN.pdf) (English translation) and the [defense slides](presentation/Zahra-Behzad-Defense-Slides-EN.pptx).

![Comparison on the Set5 butterfly image](results/butterfly.png_comparison.png)

## Contents

- [Abstract](#abstract)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Model architecture](#model-architecture)
- [Datasets](#datasets)
- [Installation](#installation)
- [Usage](#usage)
- [Web demo](#web-demo-flask)
- [Evaluation metrics](#evaluation-metrics)
- [Limitations](#limitations)
- [Future work](#future-work)
- [References](#references)
=======
This repository contains the full implementation for a study on single-image super-resolution (SISR) based on the **SRCNN** architecture (Dong et al., 2016). It includes the training/evaluation pipeline used to compare multiple architectural variants (depth, Batch Normalization, PReLU, learning-rate scheduling, batch size, and synthetic noise augmentation), and a Flask web demo that lets a user upload an image and view the super-resolved output alongside PSNR/SSIM scores.
>>>>>>> 421f1a032d0a3d76c8fdb7a36a2d097b4bc80e8f

## Abstract

Image super-resolution aims to reconstruct a high-resolution (HR) image from its low-resolution (LR) counterpart, with applications in medical imaging, satellite photography, surveillance, autonomous vehicles and augmented reality. This project implements and evaluates several variants of a CNN built on SRCNN with PyTorch, trained on Google Colab and Kaggle GPUs. The experiments vary the number of layers, the use of Batch Normalization and PReLU, learning rate scheduling and batch size, and inject synthetic noise (Gaussian and Salt & Pepper) into the training data. Quality is measured with **PSNR** and **SSIM**. As a practical deliverable, a Flask web app lets a user upload an image and view the model’s output with scores.

## Results

All experiments were trained for 200 epochs and evaluated on Set5.

| Configuration | Layers | BatchNorm | PReLU | Batch size | Scheduler | PSNR (dB) | SSIM |
|---|---|---|---|---|---|---|---|
| Base SRCNN | 3 | ✖ | ✖ | default | ✖ | 32.36 | 0.9083 |
| + Gaussian noise | 3 | ✖ | ✖ | default | ✖ | 32.36 | 0.9084 |
| + Salt & Pepper noise (S&P) | 3 | ✖ | ✖ | default | ✖ | 32.66 | 0.9128 |
| S&P, 4 layers | 4 | ✖ | ✖ | default | ✖ | 33.07 | 0.9019 ¹ |
| S&P, 4 layers + BN | 4 | ✔ | ✖ | default | ✖ | 33.07 | 0.9019 ¹ |
| S&P, 5 layers | 5 | ✖ | ✖ | default | ✖ | 32.65 | 0.9140 |
| S&P, 5 layers + BN | 5 | ✔ | ✖ | default | ✖ | 33.33 | 0.8944 |
| S&P, 5 layers + BN + PReLU | 5 | ✔ | ✔ | default | ✖ | 31.93 | 0.9190 |
| S&P, 5 layers + BN + PReLU | 5 | ✔ | ✔ | 32 | ✖ | 31.51 | 0.9097 |
| S&P, 5 layers + BN + PReLU | 5 | ✔ | ✔ | 64 | ✖ | 31.13 | 0.9009 |
| S&P, 6 layers | 6 | ✖ | ✖ | 16 | ✖ | 32.62 | 0.9099 |
| S&P, 7 layers | 7 | ✖ | ✖ | 16 | ✖ | 32.96 | 0.9167 |
| S&P, 8 layers | 8 | ✖ | ✖ | 16 | ✖ | 32.87 | 0.9137 |
| S&P, 9 layers | 9 | ✖ | ✖ | 16 | ✖ | 33.32 | 0.9191 |
| S&P, 10 layers | 10 | ✖ | ✖ | 16 | ✖ | 32.59 | 0.9079 |
| S&P, 10 layers + BN | 10 | ✔ | ✖ | 16 | ✖ | 27.27 | 0.8024 |
| **S&P, 11 layers (best)** | **11** | **✖** | **✖** | **16** | **✖** | **33.61** | **0.9255** |
| S&P, 11 layers + BN | 11 | ✔ | ✖ | 16 | ✖ | 26.17 | 0.7871 |
| S&P, 11 layers + Scheduler | 11 | ✖ | ✖ | 16 | ✔ | 32.55 | 0.9101 |

<<<<<<< HEAD
¹ The thesis reports both 0.9019 and 0.9091 for this value in different places.

### Key findings
=======
Overall conclusions from the study:
>>>>>>> 421f1a032d0a3d76c8fdb7a36a2d097b4bc80e8f

- The best result (**33.61 dB, 0.9255**) came from the 11-layer network **without** Batch Normalization, with batch size 16 and Salt & Pepper augmentation.
- Salt & Pepper augmentation improved the 3-layer baseline; Gaussian noise had a negligible effect.
- Batch Normalization severely hurt the 10- and 11-layer networks. A likely explanation is that normalization removes fine detail in deep networks trained on noisy data.
- More depth did not improve results steadily: several deeper models scored below shallower ones.
- The learning rate scheduler stabilized training but did not improve PSNR or SSIM.
- In the 5-layer BatchNorm + PReLU experiments, larger batch sizes (32, 64) lowered the final scores.

## Repository structure

```
.
├── README.md
├── SRCNN-code/                          # Training and evaluation code (11-layer model)
│   ├── .gitignore
│   ├── config.py                        # Paths, hyperparameters, train/test mode
│   ├── model.py                         # Network architecture
│   ├── dataset.py                       # Datasets and CPU/CUDA prefetchers
│   ├── imgproc.py                       # Color conversion, resizing, cropping, noise
│   ├── image_quality_assessment.py      # PSNR and SSIM
│   ├── train.py                         # Training loop with TensorBoard logging
│   ├── test.py                          # Test set evaluation and comparison images
│   ├── inference.py                     # Single-image inference
│   ├── requirements.txt
│   ├── scripts/
│   │   ├── prepare_dataset.py           # Cut images into patches
│   │   ├── split_train_valid_dataset.py # Train/validation split
│   │   └── run.py                       # Runs both steps for T91
│   ├── data/Set5/GTmod12/               # Five Set5 test images
│   ├── results/                         # Placeholder folders
│   └── samples/                         # Placeholder folder
├── visualization/                       # Flask web demo
│   ├── app.py
│   ├── imgproc.py
│   ├── requirements.txt
│   ├── templates/index.html
│   └── weights/model.pth.tar            # Weights used by the demo
├── results/                             # Outputs of the 11-layer model
│   ├── models/                          # best.pth.tar, last.pth.tar
│   ├── logs/                            # TensorBoard logs
│   └── *_comparison.png                 # Set5 comparisons
├── notebooks/
│   └── 11layers.ipynb                   # Kaggle notebook
├── thesis/
│   ├── Zahra-Behzad-Thesis-EN.pdf
│   └── Zahra-Behzad-Thesis-EN.docx
└── presentation/
    └── Zahra-Behzad-Defense-Slides-EN.pptx
```

The code here implements the 11-layer model without BatchNorm, PReLU or a scheduler. The other variants are documented in the thesis but their code is not included.

## Model architecture

| Block | Layers (each followed by ReLU unless noted) | Output channels |
|---|---|---|
| Feature extraction | 9×9, 3×3, 3×3 | 64 |
| Mapping | 5×5, 3×3, 3×3 | 32 |
| Extra | 3×3, 3×3, 3×3 | 16 |
| Reconstruction | 3×3, then 5×5 (no ReLU) | 16, then 1 |

The network works on the **Y (luminance) channel** of the YCbCr color space, because the eye is most sensitive to luminance detail. The Cb and Cr channels are merged back after inference.

<<<<<<< HEAD
Like the original SRCNN, it does not change the image size. The input is first brought to the target size (for example by bicubic upscaling) and the network restores detail.

## Datasets

- **Training and validation:** T91, cut into patches with a sliding window and split 90/10. The images are not included. `scripts/run.py` uses 33×33 patches with a step of 14.
- **Testing:** Set5.
=======
The model operates on the **Y (luma) channel** in YCbCr color space; Cb/Cr channels are carried through unchanged and merged back after inference, since the human eye is most sensitive to luminance detail.

Different experiment branches also tested:
- Batch Normalization after each convolution
- PReLU instead of ReLU
- A learning-rate scheduler
- Batch sizes of 16 / 32 / 64
- Synthetic Gaussian and Salt & Pepper noise injected into training patches

## Datasets

- **Training / validation:** [T91] dataset, split into 33×33 patches with a sliding window (`scripts/prepare_dataset.py`), then split 90/10 into train/validation (`scripts/split_train_valid_dataset.py`). In the original experiments this was uploaded to Kaggle (`/kaggle/input/srcnn-data/SRCNN/...`) — adjust `config.py` paths to match your own environment.
- **Testing:** [Set5] standard benchmark, included in `SRCNN-code/data/Set5/GTmod12`.
>>>>>>> 421f1a032d0a3d76c8fdb7a36a2d097b4bc80e8f

## Installation

```bash
git clone https://github.com/ZahraBehzad/bachelor-final-thesis.git
cd bachelor-final-thesis/SRCNN-code
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt tensorboard
```

The code needs a CUDA-capable GPU (`torch.device("cuda", 0)` in `config.py`). It was written for Kaggle, so several paths point to `/kaggle/...`. To run it elsewhere, change the paths in `config.py`, `train.py` and `test.py`.

## Usage

### 1. Prepare the data

The T91 images are not part of this repository. Create the folder `SRCNN-code/data/T91/original/`, put the images in it, then:

```bash
cd SRCNN-code/scripts
python run.py
```

### 2. Configure

In `SRCNN-code/config.py`:

- Set `mode` to `"train"` or `"test"`.
- For training, set `train_image_dir` and `valid_image_dir`, plus `batch_size`, `epochs` and the optimizer settings if needed.
- For testing, set `model_path`, for example `"../results/models/best.pth.tar"`.
- Use `salt_and_pepper_noise` and `gaussian_noise` to switch noise augmentation on or off.

### 3. Train

```bash
cd SRCNN-code
python train.py
```

A checkpoint is saved every epoch. The best one (both validation PSNR and SSIM improve) and the last one are copied to the results folder.

### 4. Evaluate

```bash
python test.py
```

Computes PSNR and SSIM on the test set and saves LR/SR/HR comparison images.

### 5. Run on a single image

```bash
python inference.py \
  --inputs_path path/to/input.png \
  --output_path path/to/output.png \
  --weights_path ../results/models/best.pth.tar
```

### View the training curves

From the repository root:

```bash
tensorboard --logdir results/logs
```

## Web demo (Flask)

```bash
cd visualization
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install flask opencv-python numpy torch torchvision scikit-image
python app.py
```

Open <http://127.0.0.1:5000> and upload a `.jpg`, `.jpeg` or `.png` image. The demo runs on the CPU.

1. The image is converted to YCbCr and the Y channel is extracted.
2. The model (`weights/model.pth.tar`) processes the Y channel.
3. The color channels are merged back.
4. The page shows the original and the output with PSNR and SSIM.

<<<<<<< HEAD
`visualization/requirements.txt` is the original project file and does not list PyTorch or scikit-image, so use the install command above.
=======
>>>>>>> 421f1a032d0a3d76c8fdb7a36a2d097b4bc80e8f

## Evaluation metrics

- **PSNR (Peak Signal-to-Noise Ratio):** pixel-level fidelity to a reference image, in dB. Higher is better.
- **SSIM (Structural Similarity Index):** similarity of luminance, contrast and structure. Closer to 1 is better.

Training and testing use `image_quality_assessment.py`. The web demo uses scikit-image.

## Limitations

- The web demo compares its output with the **input** image, not with an HR ground truth. Its scores show how much the model changed the image, not how accurate it is.
- Evaluation uses only Set5, which has five images.
- `app.py` runs Flask in debug mode and should not be exposed publicly as it is.

## Future work

- Compare with deeper architectures such as VDSR, EDSR and RCAN.
- Use more varied noise and degradation augmentation, or GAN-generated data.
- Train and test on real-world noisy data.
- Add perceptual metrics such as LPIPS.

## References

<<<<<<< HEAD
1. C. Dong, C. C. Loy, K. He, and X. Tang, “Image Super-Resolution Using Deep Convolutional Networks,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 38, no. 2, pp. 295–307, Feb. 2016.
2. J. Kim, J. K. Lee, and K. M. Lee, “Accurate Image Super-Resolution Using Very Deep Convolutional Networks,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 1646–1654.
=======
1. C. Dong, C. C. Loy, K. He, and X. Tang, "Image Super-Resolution Using Deep Convolutional Networks," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 38, no. 2, pp. 295–307, Feb. 2016.
2. J. Kim, J. K. Lee, and K. M. Lee, "Accurate Image Super-Resolution Using Very Deep Convolutional Networks," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, Las Vegas, NV, USA, 2016, pp. 1646–1654.

>>>>>>> 421f1a032d0a3d76c8fdb7a36a2d097b4bc80e8f

## Acknowledgements

Thanks to my supervisor, Dr. Roghaiyeh Tayefeh Younesi, and the faculty of the National University of Skills for their guidance throughout this project.
