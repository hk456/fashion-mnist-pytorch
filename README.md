# Fashion-MNIST Classifier (PyTorch)

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-ee4c2c?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-ff4b4b?style=flat-square)

> A convolutional neural network that recognises 10 kinds of clothing, trained from scratch in PyTorch, with an interactive web demo.

<!-- TODO: add your live demo link here once deployed -->
**Live demo:** _coming soon_

## Overview

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) is a drop-in replacement for the classic MNIST digits: 70,000 grayscale product photos (28×28 pixels) in 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot. It is harder than MNIST, because several classes look alike.

This project covers the full workflow: data exploration, a baseline, a CNN with augmentation, evaluation (confusion matrix, error analysis), and a Streamlit app that classifies sample or uploaded images.

## Results

<!-- TODO: after training, fill in the CNN and MLP rows. `python -m src.train` prints the exact line to paste. -->

| Model | Parameters | Test accuracy |
| ----- | ---------- | ------------- |
| Logistic regression (10k training images) | 7,850 | 82.0% |
| MLP (2 hidden layers) | 535,818 | XX.XX% |
| **CNN (3 conv blocks)** | 584,618 | **XX.XX%** |

Models are selected on a held-out validation split (5,000 images), and the test set is evaluated once, at the end, with the best checkpoint. After training, the plots in `reports/` show where the model fails:

![Confusion matrix](reports/cnn_confusion_matrix.png)

![Most confident mistakes](reports/cnn_mistakes.png)

## How it works

- **Data:** 55,000 training / 5,000 validation / 10,000 test images, split with a fixed seed. Training images get small random shifts and horizontal flips. Validation and test images are not augmented.
- **Model:** three blocks of (3×3 conv, batch norm, ReLU) × 2 followed by max pooling, then a small classifier with dropout. About 585k parameters, so it trains quickly.
- **Training:** AdamW optimiser, cosine learning-rate schedule, automatic mixed precision on GPU, best checkpoint chosen by validation accuracy. The default hyperparameters are standard values, not tuned.
- **Demo preprocessing:** Fashion-MNIST items are light on a dark background. Uploaded photos are usually the opposite, so the app detects a light border and inverts the image, then pads it to a square and resizes to 28×28.

## Run it yourself

```bash
git clone https://github.com/hk456/fashion-mnist-pytorch.git
cd fashion-mnist-pytorch
pip install -r requirements.txt

python -m src.train                 # trains the CNN (downloads the dataset on first run)
python -m src.train --model mlp     # optional: fully connected baseline
streamlit run app.py                # launch the web demo
jupyter lab notebooks/              # exploration and results
```

Handy options: `--epochs 30`, `--batch-size 256`, `--lr 1e-3`. For a very quick check that everything works, run `python -m src.train --subset 2000 --epochs 2`. Training uses the GPU automatically if one is available.

## Project structure

```
fashion-mnist-pytorch/
├── src/
│   ├── data.py          # dataset, augmentation, train/val/test loaders
│   ├── model.py         # CNN and MLP
│   ├── train.py         # training, evaluation, plots, sample export
│   └── predict.py       # load a model and classify any image
├── app.py               # Streamlit demo
├── notebooks/           # EDA, baseline, results
├── models/              # trained checkpoints and metrics (cnn.pt, cnn_metrics.json)
├── reports/             # training curves, confusion matrix, worst mistakes
├── samples/             # one test image per class for the demo
├── requirements.txt
└── README.md
```

## Deploying the demo

Commit `models/cnn.pt` and `samples/` (they are small), then deploy `app.py` on [Streamlit Community Cloud](https://streamlit.io/cloud). The default PyTorch download from PyPI is very large; for deployment, put `--extra-index-url https://download.pytorch.org/whl/cpu` on the first line of `requirements.txt` to get the small CPU-only build. Don't do this on your own machine, because it would replace your GPU build.

## Limitations and next steps

- The model only knows centred, single items on a plain background. Photos of people wearing clothes, or cluttered scenes, will fool it.
- Shirt, T-shirt/top, Pullover and Coat are very similar at 28×28, and they account for most of the errors.
- Next: tune the hyperparameters, try stronger augmentation, average several seeds, or fine-tune a pretrained network.

## Author

Harish ([@hk456](https://github.com/hk456))