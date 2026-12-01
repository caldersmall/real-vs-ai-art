# Real Art or AI? Teaching a Neural Network to Tell the Difference

Calder Small · Data Science · West Virginia University
Presented at the WVU Fall Undergraduate Research Symposium, December 2026

AI image generators can now produce art that a lot of people can't tell apart from human work. For this project I wanted to see whether a neural network can do it: how accurately a CNN can separate real artwork from AI-generated artwork, whether transfer learning beats training from scratch, what the model is actually picking up on, and whether it still works once an image has been edited the way images get edited online.

![Accuracy summary](figures/accuracy_summary.png)

## Results

| Model | Test accuracy | 95% CI | ROC-AUC | Real art flagged as AI |
| --- | --- | --- | --- | --- |
| Baseline, midterm features (color, edge, texture) | 90.8% | | | |
| Baseline + frequency features (logistic regression) | 98.7% | 98.3–99.0% | 0.998 | 1.3% |
| CNN from scratch (PyTorch) | 99.3% | 99.0–99.6% | 0.9995 | 0.55% |
| **ResNet-18, fine-tuned** | **99.8%** | 99.7–99.9% | 0.9999 | 0.25% |
| ResNet-18, robust-trained | 99.1% | 98.8–99.4% | 0.9998 | 0.31% |

All numbers are on a held-out test set of 3,247 images that wasn't used for training or model selection.

- **Transfer learning wins.** ResNet-18 made 6 mistakes out of 3,247 and beat the CNN from scratch (McNemar test, p < 0.001).
- **The models rely on fine texture.** In the frequency analysis, AI images have much less high-frequency energy than real paintings. Grad-CAM shows the network looking at detailed regions (trees, buildings, water) rather than one main subject.
- **That makes them fragile.** A Gaussian blur of σ = 1 pixel, or halving the resolution, drops every standard model to about 50%, a coin flip. Retraining ResNet-18 with blur, JPEG compression, downscaling and noise mixed into training kept it at 96% under blur and downscaling, for a cost of 0.7 points of clean accuracy.

![Robustness](figures/robustness_summary.png)

## Data

[Real and Fake (AI-Generated) Art Images](https://www.kaggle.com/datasets/doctorstrange420/real-and-fake-ai-generated-art-images-dataset) on Kaggle: 21,642 images (10,821 real, 10,821 AI-generated), all 256 × 256 JPEG. Split 70/15/15 into 15,149 train, 3,246 validation and 3,247 test images.

Before training I checked whether a model could cheat:

- File format and JPEG quality are identical across classes. A classifier on those alone scores 50%.
- AI files are smaller on average (11.1 KB vs. 15.2 KB). Adding file size gets a metadata-only classifier to 70%, which is consistent with AI images having less fine detail.
- 70 near-duplicate images (found with a perceptual hash) were kept within a single split. 12 pictures show up in both the Real and Fake folders, so the dataset has some label noise.

## Methods

1. **Baseline:** logistic regression on 37 hand-crafted features (color statistics, edge strength, texture/orientation, noise residual, and radial frequency bands). I also report the average over 5 re-splits.
2. **CNN from scratch:** 5 conv blocks (conv-BN-ReLU ×2 + max-pool), global average pooling, dropout. 2.4M parameters.
3. **ResNet-18:** ImageNet-pretrained. Stage 1 trains only the new output layer with the backbone frozen; stage 2 fine-tunes everything at a lower learning rate. 11.2M parameters.
4. **Robust ResNet-18:** same as above, but half of each training batch is randomly JPEG-compressed, blurred, downscaled or noised.

Training uses random 224 px crops and horizontal flips with no resizing, since resizing smooths out the fine detail that separates the classes. Early stopping on validation loss. Evaluation includes bootstrap confidence intervals, McNemar tests, a robustness sweep, Grad-CAM, and calibration (ECE).

## Limitations

Most real images in this dataset are classic paintings, while many of the AI images look photographic. Some of what the models learned may be "painting vs. photo" rather than "human vs. AI." The most confident mistakes point that way: an impressionist-style AI image was classified as real with 98% confidence.

![Most confident mistakes](figures/fig11_confident_mistakes.png)

Other limits: one dataset, 256 px images, and the generators behind the AI images aren't documented. Next I'd like to test on newer generators and on AI images made in classic painting styles.

## Running it

Open `real_vs_ai_art.ipynb` in Google Colab, set the runtime to a T4 GPU, and run all cells. The notebook downloads the dataset from Kaggle (a free Kaggle API token may be needed) and saves results and figures to Google Drive. A full run takes about an hour.

`scripts/make_summary_charts.py` rebuilds the two summary charts from `results/results.json`.

## Repository

```
real_vs_ai_art.ipynb          full pipeline: audit, baseline, CNN, ResNet-18, evaluation, robustness, Grad-CAM, demo
results/results.json          all metrics from the final run
results/results_table.csv     model comparison table
figures/                      figures used on the poster
scripts/make_summary_charts.py
requirements.txt
```

## References

- K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.
- R. Selvaraju et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017.
- PyTorch and torchvision.
