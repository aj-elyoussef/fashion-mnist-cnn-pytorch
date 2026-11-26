"""Fashion-MNIST loading, splitting, normalisation and augmentation."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
VAL_SIZE = 6_000


def _to_float(images: torch.Tensor) -> torch.Tensor:
    return images.unsqueeze(1).float() / 255.0


def load_data(data_dir: str, batch_size: int, seed: int):
    """Return train, validation and test loaders (54k / 6k / 10k images)."""
    train_raw = datasets.FashionMNIST(data_dir, train=True, download=True)
    test_raw = datasets.FashionMNIST(data_dir, train=False, download=True)

    x, y = _to_float(train_raw.data), train_raw.targets
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    val_idx, train_idx = order[:VAL_SIZE], order[VAL_SIZE:]

    # Statistics come from the training split only, which avoids data leakage.
    mean, std = x[train_idx].mean(), x[train_idx].std()

    def make_loader(images, labels, shuffle):
        dataset = TensorDataset((images - mean) / std, labels)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return (
        make_loader(x[train_idx], y[train_idx], True),
        make_loader(x[val_idx], y[val_idx], False),
        make_loader(_to_float(test_raw.data), test_raw.targets, False),
    )


def random_shift(images: torch.Tensor, pad: int = 2) -> torch.Tensor:
    """Shift each image by up to `pad` pixels (training augmentation only).

    Border pixels are repeated, so the background stays consistent.
    """
    n, _, h, w = images.shape
    padded = F.pad(images, (pad, pad, pad, pad), mode="replicate")
    tops = torch.randint(0, 2 * pad + 1, (n,)).tolist()
    lefts = torch.randint(0, 2 * pad + 1, (n,)).tolist()
    return torch.stack(
        [padded[i, :, t:t + h, l:l + w] for i, (t, l) in enumerate(zip(tops, lefts))]
    )
