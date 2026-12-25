"""Fashion-MNIST data loading and preprocessing."""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
# Pixel mean / std of the training set (28x28 grayscale, values in [0, 1])
MEAN, STD = 0.2860, 0.3530


def train_transform() -> transforms.Compose:
    """Light augmentation: small shifts and left-right flips."""
    return transforms.Compose([
        transforms.RandomCrop(28, padding=2),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])


def get_loaders(data_dir="data", batch_size=128, val_size=5000, seed=42,
                num_workers=2, subset=None):
    """Return train / validation / test loaders.

    The 60,000 training images are split into train and validation using a
    fixed seed. The validation set uses the plain (non-augmented) transform.
    `subset` limits every split to a few samples for quick smoke tests.
    """
    train_aug = datasets.FashionMNIST(data_dir, train=True, download=True,
                                      transform=train_transform())
    train_plain = datasets.FashionMNIST(data_dir, train=True, download=True,
                                        transform=eval_transform())
    test_ds = datasets.FashionMNIST(data_dir, train=False, download=True,
                                    transform=eval_transform())

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_aug), generator=g).tolist()
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    test_idx = list(range(len(test_ds)))
    if subset:
        train_idx, val_idx = train_idx[:subset], val_idx[:max(subset // 4, 256)]
        test_idx = test_idx[:subset]

    pin = torch.cuda.is_available()
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin,
                  persistent_workers=num_workers > 0)
    train_loader = DataLoader(Subset(train_aug, train_idx), shuffle=True, **common)
    val_loader = DataLoader(Subset(train_plain, val_idx), shuffle=False, **common)
    test_loader = DataLoader(Subset(test_ds, test_idx), shuffle=False, **common)
    return train_loader, val_loader, test_loader