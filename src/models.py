"""Model definitions: baseline SimpleCNN and ResNet-18 wrapper.

Both models output ONE raw logit per image (no sigmoid). Train with
nn.BCEWithLogitsLoss; at prediction time sigmoid(logit) > 0.5 means FAKE.
"""

import torch
import torch.nn as nn
import torchvision


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Conv (find patterns) -> ReLU (keep strong signals) -> MaxPool (halve size)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Baseline CNN trained from scratch for 32x32 RGB images.

    Shapes: 32x32x3 -> 16x16x32 -> 8x8x64 -> 4x4x128 -> 2048 -> 128 -> 1.
    """

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        self.head = nn.Sequential(
            nn.Flatten(),  # 4 * 4 * 128 = 2048
            nn.Linear(2048, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, 1)."""
        return self.head(self.features(x))


def build_resnet18(pretrained: bool = True) -> nn.Module:
    """ResNet-18 with the 1000-class layer replaced by a 1-output head."""
    weights = "IMAGENET1K_V1" if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def set_resnet_stage(model: nn.Module, stage: int) -> None:
    """Configure which ResNet layers are trainable.

    Stage 1: freeze the backbone, train only the new head (model.fc).
    Stage 2: unfreeze everything for gentle full fine-tuning.
    After calling, build the optimizer from trainable_parameters(model).
    """
    if stage not in (1, 2):
        raise ValueError(f"stage must be 1 or 2, got {stage}")
    for p in model.parameters():
        p.requires_grad = stage == 2
    for p in model.fc.parameters():
        p.requires_grad = True


def trainable_parameters(model: nn.Module):
    """Parameters with requires_grad=True (pass to the optimizer)."""
    return [p for p in model.parameters() if p.requires_grad]


def count_parameters(model: nn.Module) -> int:
    """Total parameter count (for the documentation)."""
    return sum(p.numel() for p in model.parameters())


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Build a model by config name: 'simple_cnn' or 'resnet18'."""
    if name == "simple_cnn":
        return SimpleCNN()
    if name == "resnet18":
        return build_resnet18(pretrained)
    raise ValueError(f"Unknown model: {name}")


if __name__ == "__main__":
    # Quick shape / parameter sanity check.
    cnn = SimpleCNN()
    print("SimpleCNN", cnn(torch.randn(4, 3, 32, 32)).shape, count_parameters(cnn))
    rn = build_resnet18(pretrained=False)
    set_resnet_stage(rn, 1)
    print("ResNet18 ", rn(torch.randn(4, 3, 128, 128)).shape, count_parameters(rn),
          "trainable stage1:", sum(p.numel() for p in trainable_parameters(rn)))
