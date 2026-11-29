"""HO3D model factory: shared GenHOI heads with ResNet-50 or frozen DINOv2."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from main.model import get_model as get_control_model
from main.config import cfg


class FeatureProjection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(768, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        nn.init.normal_(self.conv.weight, std=0.001)

    def forward(self, value, size):
        value = self.conv(value)
        value = F.interpolate(value, size=size, mode="bilinear", align_corners=False)
        return self.relu(self.bn(value))


class DinoBackbone(nn.Module):
    channels = {
        "stride2": 64,
        "stride4": 256,
        "stride8": 512,
        "stride16": 1024,
        "stride32": 2048,
    }

    def __init__(self, pretrained=True):
        super().__init__()
        if not (Path(cfg.dinov2_repo_dir) / "hubconf.py").is_file():
            raise FileNotFoundError(
                "Set dinov2_repo_dir to a local DINOv2 checkout containing hubconf.py"
            )
        self.dinov2 = torch.hub.load(
            cfg.dinov2_repo_dir, "dinov2_vitb14", source="local", pretrained=False
        )
        if pretrained:
            self.dinov2.load_state_dict(
                torch.load(
                    cfg.dinov2_weights_path, map_location="cpu", weights_only=True
                ),
                strict=True,
            )
        self.dinov2.requires_grad_(False)
        self.dinov2.eval()
        self.projections = nn.ModuleDict(
            {
                name: FeatureProjection(channels)
                for name, channels in self.channels.items()
            }
        )

    def train(self, mode=True):
        super().train(mode)
        self.dinov2.eval()
        return self

    def forward(self, image):
        height, width = image.shape[-2:]
        with torch.no_grad():
            # The archived HO3D variant used 224x224 crops and these pre-norm patch tokens.
            resized = F.interpolate(
                image, size=(224, 224), mode="bilinear", align_corners=False
            )
            tokens = self.dinov2.forward_features(resized)["x_prenorm"][:, 1:]
            features = tokens.transpose(1, 2).reshape(image.shape[0], 768, 16, 16)
        pyramid = {}
        for name, projection in self.projections.items():
            stride = int(name.removeprefix("stride"))
            pyramid[name] = projection(features, (height // stride, width // stride))
        return pyramid["stride32"], pyramid


def verify_backbone_only_change(model):
    unchanged = {
        name: tuple(value.shape)
        for name, value in model.state_dict().items()
        if not name.startswith("backbone_net.")
    }
    if unchanged != model._control_non_encoder_schema:
        raise RuntimeError(
            "A non-encoder module changed relative to the previous HO3D control"
        )
    if any(
        parameter.requires_grad for parameter in model.backbone_net.dinov2.parameters()
    ):
        raise RuntimeError(
            "DINOv2 must remain frozen, matching the archived HO3D encoder"
        )
    return len(unchanged)


def get_model(mode, backbone="dinov2"):
    if backbone not in ("dinov2", "resnet50"):
        raise ValueError("backbone must be dinov2 or resnet50")
    if backbone == "resnet50":
        return get_control_model(mode)
    # Construct the control first: task heads/decoder receive the same initial values
    # and RNG state as the preceding experiment, rather than being reinitialized.
    model = get_control_model(mode)
    model._control_non_encoder_schema = {
        name: tuple(value.shape)
        for name, value in model.state_dict().items()
        if not name.startswith("backbone_net.")
    }
    # Encoder construction must not advance the training RNG relative to the control.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        backbone = DinoBackbone(pretrained=mode == "train")
    model.backbone_net = backbone
    model.freeze_stages()
    verify_backbone_only_change(model)
    print(
        f"DINOv2 frozen parameters: {sum(p.numel() for p in backbone.dinov2.parameters())}; unchanged non-encoder state entries: {len(model._control_non_encoder_schema)}",
        flush=True,
    )
    return model
