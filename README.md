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
