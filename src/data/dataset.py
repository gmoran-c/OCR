from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import EMNIST


CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
SAMPLE_SIZE = 28


def emnist_transform():
    return transforms.Compose(
        [
            transforms.Lambda(
                lambda image: transforms.functional.rotate(
                    transforms.functional.hflip(image), -90
                )
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )


def prediction_transform():
    return transforms.Compose(
        [
            transforms.Resize((SAMPLE_SIZE, SAMPLE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )


def create_data_loaders(
    data_dir: str | Path,
    batch_size: int = 128,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    transform = emnist_transform()
    data_dir = Path(data_dir)

    train_dataset = EMNIST(
        root=data_dir,
        split="byclass",
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = EMNIST(
        root=data_dir,
        split="byclass",
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def label_to_character(label: int) -> str:
    if 0 <= label < len(CLASSES):
        return CLASSES[label]
    raise ValueError(f"Unsupported EMNIST byclass label: {label}")
