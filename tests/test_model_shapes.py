"""ResNet architecture and offline construction checks."""
import ast
import inspect

import pytest
import torch
from torchvision.models import resnet18

from asl.config import load_config
from asl.models import resnet18_scratch
from asl.models.pretrained import build_pretrained_resnet18
from asl.models.registry import build_model, count_parameters
from asl.models.resnet18_scratch import BasicBlock, ResNet18


@pytest.fixture(autouse=True)
def limit_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize('pretrained', [False, True])
@pytest.mark.parametrize('size', [96, 128, 224])
def test_forward_shape(pretrained, size):
    cfg = load_config('configs/base.yaml', {'model.pretrained': pretrained})
    model = build_model(cfg, load_weights=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, size, size)).shape == (2, 26)


def test_scratch_param_count_and_architecture():
    model = ResNet18(26)
    reference = resnet18(weights=None, num_classes=26)
    assert 11_100_000 < count_parameters(model)[0] < 11_300_000
    assert count_parameters(model) == count_parameters(reference)
    # Loading identical weights makes both independent forward implementations agree.
    model.load_state_dict(reference.state_dict())
    model.eval()
    reference.eval()
    image = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        torch.testing.assert_close(model(image), reference(image))


def test_scratch_does_not_import_torchvision_models():
    tree = ast.parse(inspect.getsource(resnet18_scratch))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not item.name.startswith('torchvision') for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or '').startswith('torchvision')


def test_skip_connection():
    block = BasicBlock(3, 8, stride=2)
    output = block(torch.randn(2, 3, 16, 16, requires_grad=True))
    assert output.shape == (2, 8, 8, 8)
    output.sum().backward()
    assert block.conv1.weight.grad is not None
    assert block.downsample[0].weight.grad is not None


def test_freeze_backbone():
    model = build_pretrained_resnet18(26, freeze_backbone=True, load_weights=False)
    assert all(p.requires_grad == name.startswith('fc.') for name, p in model.named_parameters())


def test_pretrained_requests_imagenet_v1(monkeypatch):
    import torchvision.models as models
    original = models.resnet18
    seen = []

    def fake(*, weights):
        seen.append(weights)
        return original(weights=None)

    monkeypatch.setattr(models, 'resnet18', fake)
    build_pretrained_resnet18(26)
    assert seen == [models.ResNet18_Weights.IMAGENET1K_V1]
