# OCR

> Handwritten character recognition for converting scanned text into digital Markdown.

> [!WARNING]
> **Work in Progress:** This repository is under active development and is not yet feature-complete or production-ready.

OCR is an experimental project focused on detecting handwritten characters on paper and turning them into editable text. The first milestone is to build a neural network that recognizes individual handwritten characters and maps them to their digital ASCII representation.

## Status

**Early development**

The first single-character recognizer is implemented. It currently trains a convolutional neural network on the EMNIST `byclass` split, supports 62 alphanumeric labels, and provides a command-line inference script.

## Project Goals

- Detect handwritten characters in an image
- Recognize individual characters with a neural network
- Convert recognized characters into plain text
- Export the result in Markdown (`.md`) format
- Expand from ASCII characters to complete pages and common text symbols

## Planned Workflow

1. Capture or scan a handwritten document.
2. Preprocess the image to normalize size, contrast, and orientation.
3. Segment the document into individual characters or words.
4. Run the recognition model over each segment.
5. Assemble the predictions into text.
6. Save the generated content as a Markdown file.

## Project Structure

The initial implementation is organized around the single-character recognition pipeline:

```text
OCR/
├── data/
│   ├── raw/                 # Original handwritten datasets
│   ├── processed/           # Normalized character images
│   └── splits/              # Train, validation, and test metadata
├── src/
│   ├── data/
│   │   ├── dataset.py       # Dataset loading and labels
│   │   ├── preprocessing.py # Resize, grayscale, and normalization
│   │   └── augmentation.py  # Controlled image transformations
│   ├── models/
│   │   └── character_cnn.py # Single-character classifier
│   ├── training/
│   │   ├── train.py         # Training entry point
│   │   └── evaluate.py      # Metrics and reporting
│   └── inference/
│       └── predict.py       # Load a model and recognize one image
├── models/
│   └── .gitkeep             # Trained model artifacts
├── notebooks/
│   └── experiments.ipynb    # Dataset and model experiments
├── tests/
│   ├── test_preprocessing.py
│   ├── test_dataset.py
│   └── test_predict.py
├── configs/
│   └── default.yaml         # Dataset and training parameters
├── scripts/
│   └── prepare_data.py      # Dataset preparation entry point
├── requirements.txt
├── pyproject.toml
├── README.md
└── LICENSE
```

The recognizer will start with fixed-size grayscale images, such as `28x28` pixels, and a CNN trained on a standard character dataset. Keeping dataset, preprocessing, model, training, evaluation, and inference responsibilities separate will make the recognizer reusable when full-page OCR is added.

## Technology

The final implementation and framework have not been selected. Candidate components include a neural-network framework for training and model inference, and an image-processing library for scanning and character segmentation.

## Recognition Dataset

The initial recognizer can use **EMNIST** for handwritten digits and Latin letters, or **HASYv2** for handwritten symbols.

### EMNIST

Torchvision provides EMNIST directly:

```python
from torchvision.datasets import EMNIST
from torchvision import transforms

transform = transforms.Compose([
    transforms.ToTensor(),
])

train_dataset = EMNIST(
    root="./data",
    split="byclass",
    train=True,
    download=True,
    transform=transform,
)
```

The `byclass` split provides 62 classes: digits (`0-9`), uppercase letters (`A-Z`), and lowercase letters (`a-z`). It does not provide the requested punctuation or symbol classes.

### HASYv2

HASYv2 contains 369 handwritten symbol classes and is useful for recognizing mathematical and special symbols. It is not currently provided as a built-in Torchvision dataset, so it must be downloaded separately and loaded from the local dataset files.

HASYv2 is not a guaranteed source for every requested ASCII character. The project must use its class metadata to map class IDs to actual symbols and verify that the following targets are present:

- Quotation marks: `"` and `'`
- Arithmetic symbols: `*`, `+`, `-`, `/`
- Brackets: `(`, `)`, `[`, `]`, `{`, `}`

The final implementation should expose a single label table containing only the symbols supported by the recognizer. For example:

```python
CLASSES = [
    "\"", "'", "*", "+", "-", "/",
    "(", ")", "[", "]", "{", "}",
]
```

Preprocessing for HASYv2 should include grayscale conversion, resizing to a consistent image shape, normalization, and review of the dataset's image orientation. A custom `Dataset` or PyTorch `ImageFolder`-style loader can then feed its selected symbols into the character CNN.

Using HASYv2 alone is appropriate for a symbol recognizer when the desired classes are confirmed in the dataset. For complete alphanumeric and symbol recognition, combine HASYv2 with a dataset such as EMNIST and merge only the unique, normalized class labels.

## Roadmap

- [x] Define the project structure
- [ ] Collect and prepare a handwritten-character dataset
- [ ] Build a character preprocessing pipeline
- [ ] Train an initial character-recognition model
- [ ] Add character extraction and segmentation
- [ ] Assemble recognized characters into text
- [ ] Export output as Markdown
- [ ] Evaluate accuracy and improve the model

## Getting Started

For environment setup, training, prediction, and guidance on reading the reported metrics, see [Training and Usage Commands](COMMANDS.md).

Quick start: create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train the recognizer:

```bash
python -m src.training.train --epochs 10 --batch-size 128
```

EMNIST is downloaded automatically into `data/EMNIST`. The best model is saved to `models/character_cnn.pt`.

Recognize an image containing one centered character:

```bash
python -m src.inference.predict path/to/character.png --model models/character_cnn.pt
```

Run the local tests:

```bash
pytest -q
```

## Contributing

Contributions, suggestions, and dataset recommendations are welcome. Please open an issue to discuss an idea or submit a pull request with a focused change.
