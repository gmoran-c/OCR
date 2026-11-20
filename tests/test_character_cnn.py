import torch

from src.models.character_cnn import CharacterCNN


def test_character_cnn_output_shape():
    model = CharacterCNN(num_classes=62)
    images = torch.randn(4, 1, 28, 28)

    output = model(images)

    assert output.shape == (4, 62)
