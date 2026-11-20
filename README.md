# OCR

> Handwritten character recognition for converting scanned text into digital Markdown.

OCR is an experimental project focused on detecting handwritten characters on paper and turning them into editable text. The first milestone is to build a neural network that recognizes individual handwritten characters and maps them to their digital ASCII representation.

## Status

**Early development**

This repository is currently in the research and setup phase. The recognition model, training pipeline, and image-processing workflow have not been implemented yet.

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

## Roadmap

- [ ] Define the project structure
- [ ] Collect and prepare a handwritten-character dataset
- [ ] Build a character preprocessing pipeline
- [ ] Train an initial character-recognition model
- [ ] Add character extraction and segmentation
- [ ] Assemble recognized characters into text
- [ ] Export output as Markdown
- [ ] Evaluate accuracy and improve the model

## Getting Started

The application is not ready to run yet. Development setup, training instructions, and usage examples will be added after the initial implementation is available.

## Contributing

Contributions, suggestions, and dataset recommendations are welcome. Please open an issue to discuss an idea or submit a pull request with a focused change.
