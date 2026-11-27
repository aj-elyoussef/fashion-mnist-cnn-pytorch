# Fashion-MNIST Image Classification with a CNN (PyTorch)

An end-to-end deep learning pipeline that classifies 28×28 greyscale clothing images into 10 classes. It compares a compact convolutional neural network (CNN) with a fully connected (MLP) baseline.

## Highlights

- **Framework:** PyTorch
- **Architecture:** two convolutional blocks and a dense classifier (468,010 trainable parameters)
- **Sound evaluation:** the best model is chosen on validation data, then scored on the test set
- **Traceable results:** the training script writes the metrics, plots and the Results section below
- **Automation:** GitHub Actions runs the tests and, on request, the training

## Results

<!-- RESULTS:START -->
| Model | Parameters | Epochs | Best val. accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| MLP baseline | 235,146 | 12 | 87.58% | 86.87% | 0.8682 |
| CNN | 468,010 | 12 | 93.67% | 93.07% | 0.9307 |

### MLP baseline per-class results

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| T-shirt/top | 0.818 | 0.800 | 0.809 |
| Trouser | 0.990 | 0.973 | 0.981 |
| Pullover | 0.769 | 0.775 | 0.772 |
| Dress | 0.861 | 0.899 | 0.880 |
| Coat | 0.773 | 0.794 | 0.783 |
| Sandal | 0.961 | 0.945 | 0.953 |
| Shirt | 0.667 | 0.630 | 0.648 |
| Sneaker | 0.927 | 0.944 | 0.936 |
| Bag | 0.966 | 0.973 | 0.970 |
| Ankle boot | 0.947 | 0.954 | 0.951 |

![MLP baseline training curves](results/mlp/curves.png)

![MLP baseline confusion matrix](results/mlp/confusion_matrix.png)

### CNN per-class results

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| T-shirt/top | 0.891 | 0.882 | 0.886 |
| Trouser | 0.995 | 0.986 | 0.990 |
| Pullover | 0.920 | 0.900 | 0.910 |
| Dress | 0.925 | 0.928 | 0.927 |
| Coat | 0.871 | 0.919 | 0.894 |
| Sandal | 0.988 | 0.984 | 0.986 |
| Shirt | 0.786 | 0.774 | 0.780 |
| Sneaker | 0.961 | 0.980 | 0.970 |
| Bag | 0.993 | 0.988 | 0.990 |
| Ankle boot | 0.979 | 0.966 | 0.972 |

![CNN training curves](results/cnn/curves.png)

![CNN confusion matrix](results/cnn/confusion_matrix.png)
<!-- RESULTS:END -->

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research. `torchvision` downloads it automatically.

| Split | Images | Used for |
|---|---:|---|
| Training | 54,000 | Learning the weights |
| Validation | 6,000 | Choosing the best epoch |
| Test | 10,000 | Final evaluation |

Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

## Architecture

```text
Input                                            1 × 28 × 28
Block 1: [Conv 3×3 → BatchNorm → ReLU] × 2
         MaxPool → Dropout 0.25                 32 × 14 × 14
Block 2: [Conv 3×3 → BatchNorm → ReLU] × 2
         MaxPool → Dropout 0.25                 64 × 7 × 7
Head:    Flatten → Linear 128 → ReLU
         Dropout 0.5 → Linear 10                10 class scores
```

### Why a CNN?

- **Spatial structure:** convolutions learn from neighbouring pixels, such as edges and shapes. An MLP flattens the image and loses that layout.
- **Weight sharing:** each filter is reused across the whole image.
- **Right-sized:** the images are small, so a compact network is practical to train on a CPU and simple to explain.

Most of the CNN's parameters are in the first dense layer. It also has about twice as many parameters as the MLP baseline (235,146), so the comparison does not isolate the effect of convolution.

## Training setup

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimiser | AdamW (weight decay 0.01) |
| Schedule | One-cycle, peak learning rate 0.003 |
| Batch size / epochs | 128 / 12 |
| Augmentation | Random shift of up to 2 pixels (training only) |
| Normalisation | Mean and standard deviation of the training split |
| Seed | 42 |

Both models use the same settings. Results can differ slightly between machines and library versions.

## Quick start

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
pytest -v
python train.py --model mlp
python train.py --model cnn
```

For a quick trial run, add `--epochs 1`. Note that this overwrites that model's saved results.

## Train on GitHub (no local setup)

1. Open the **Actions** tab and select **Train models**.
2. Choose **Run workflow**.
3. When it finishes, the results are committed to the repository. They can also be downloaded from the run's **results** artifact.

If the final commit step is refused, check the repository's workflow permissions and branch rules, or use the artifact.

## Project structure

```text
├── train.py              # Training and evaluation entry point
├── src/
│   ├── data.py           # Loading, splitting, augmentation
│   ├── model.py          # CNN and MLP baseline
│   ├── metrics.py        # Accuracy, precision, recall, F1
│   └── report.py         # Plots and README results
├── tests/                # Unit tests
├── results/              # Generated metrics and plots
└── .github/workflows/    # Test and training automation
```

## Limitations

- Small, centred greyscale images do not represent real-world product photos.
- Results come from one random seed, with no variance estimate.
- No systematic hyperparameter search was carried out.

## Possible extensions

- Report the mean and spread over several seeds.
- Add an ablation study (no augmentation, no batch normalisation).
- Add a prediction script or a small web demo.

## Acknowledgements

Built with the help of Claude, an AI model by Anthropic.

## Licence

MIT. See [LICENSE](LICENSE).
