"""ResNet architecture and offline construction checks."""
import ast
import inspect

import pytest
import torch
from torchvision.models import resnet18

from asl.config import load_config
from asl.models import resnet18_scratch
from asl.models.mobilenet_v2 import MobileNetV2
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


def test_mobilenet_v2_matches_asl_diagram():
    cfg = load_config('configs/scratch_comparison.yaml', {'model.name': 'mobilenet_v2'})
    model = build_model(cfg).eval()
    assert isinstance(model, MobileNetV2)
    assert [len(stage) for stage in model.stages] == [1, 2, 3, 4, 3, 3, 1]
    assert isinstance(model.stages[0][0].expand, torch.nn.Identity)
    assert model.dropout.p == 0.2
    shapes = [(16, 112), (24, 56), (32, 28), (64, 14), (96, 14), (160, 7), (320, 7)]
    with torch.inference_mode():
        image = torch.randn(1, 3, 224, 224)
        x = model.stem(image)
        assert x.shape == (1, 32, 112, 112)
        for stage, (channels, side) in zip(model.stages, shapes):
            assert not stage[0].use_skip
            assert all(block.use_skip for block in stage[1:])
            for block in stage:
                depthwise = block.depthwise[0]
                assert depthwise.groups == depthwise.in_channels == depthwise.out_channels
                assert isinstance(block.project[-1], torch.nn.BatchNorm2d)
            x = stage(x)
            assert x.shape == (1, channels, side, side)
        assert model.head(x).shape == (1, 1280, 7, 7)
        assert model(image).shape == (1, 26)

    import torchvision.models as models
    reference = models.mobilenet_v2(weights=None, num_classes=26)
    assert count_parameters(model) == count_parameters(reference)
