import argparse
from pathlib import Path

import torch
from PIL import Image

from src.data.dataset import label_to_character, prediction_transform
from src.models.character_cnn import CharacterCNN


def predict(image_path: str | Path, model_path: str | Path) -> tuple[str, float]:
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = CharacterCNN(num_classes=62)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    image = Image.open(image_path).convert("L")
    tensor = prediction_transform()(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = model(tensor).softmax(dim=1)
        confidence, label = probabilities.max(dim=1)

    label = label.item()
    return label_to_character(label), confidence.item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize a single character")
    parser.add_argument("image")
    parser.add_argument("--model", default="./models/character_cnn.pt")
    args = parser.parse_args()

    character, confidence = predict(args.image, args.model)
    print(f"{character} ({confidence:.2%})")


if __name__ == "__main__":
    main()
