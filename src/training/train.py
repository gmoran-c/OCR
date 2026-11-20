import argparse
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from src.data.dataset import create_data_loaders
from src.models.character_cnn import CharacterCNN


def train_epoch(
    model, loader, criterion, optimizer, device, description: str
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=description, unit="batch")
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
        progress.set_postfix(
            loss=f"{total_loss / total:.4f}",
            acc=f"{correct / total:.2%}",
        )

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model, loader, criterion, device, description: str
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=description, unit="batch")
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
        progress.set_postfix(
            loss=f"{total_loss / total:.4f}",
            acc=f"{correct / total:.2%}",
        )

    return total_loss / total, correct / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the character recognizer")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--model-dir", default="./models")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    train_loader, test_loader = create_data_loaders(
        args.data_dir,
        batch_size=args.batch_size,
    )
    model = CharacterCNN(num_classes=62).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_accuracy = 0.0
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "character_cnn.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            description=f"Train {epoch}/{args.epochs}",
        )
        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            criterion,
            device,
            description=f"Eval  {epoch}/{args.epochs}",
        )
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss={train_loss:.4f} acc={train_accuracy:.4%} | "
            f"test loss={test_loss:.4f} acc={test_accuracy:.4%}"
        )

        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(model.state_dict(), model_path)

    print(f"Best test accuracy: {best_accuracy:.4%}")
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
