import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.data import random_shift
from src.model import BaselineMLP, FashionCNN, count_parameters


@pytest.mark.parametrize("model_class", [FashionCNN, BaselineMLP])
def test_output_shape(model_class):
    assert model_class()(torch.randn(4, 1, 28, 28)).shape == (4, 10)


def test_parameter_counts():
    assert count_parameters(FashionCNN()) == 468_010
    assert count_parameters(BaselineMLP()) == 235_146


def test_random_shift_keeps_shape():
    assert random_shift(torch.randn(8, 1, 28, 28)).shape == (8, 1, 28, 28)
