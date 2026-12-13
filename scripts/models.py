"""Shared model definitions and trainable-vs-updated parameter audit utilities."""
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from torchvision import models
import timm


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class AblationA(nn.Module):
    """ResNet-50 (conv1..layer3, fine-tuned) + GAP + MLP(1024->256->2)."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        r = models.resnet50(weights=w)
        self.backbone = nn.Sequential(
            r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x).mean(dim=(2, 3))
        return self.classifier(f)


class AblationB(nn.Module):
    """ResNet-50 (conv1..layer3) + 1x1 projection (1024->512) + GAP + MLP(512->256->2)."""

    def __init__(self, num_classes: int = 2, d_model: int = 512, pretrained: bool = True):
        super().__init__()
        w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        r = models.resnet50(weights=w)
        self.backbone = nn.Sequential(
            r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3
        )
        self.channel_reduce = nn.Conv2d(1024, d_model, 1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.channel_reduce(self.backbone(x)).mean(dim=(2, 3))
        return self.classifier(f)


class CNNViTFusion(nn.Module):
    """CNN-ViT fusion with pos_embed registered in __init__ BEFORE optimizer creation."""

    def __init__(
        self,
        num_classes: int = 2,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        pretrained: bool = True,
        use_pos_embed: bool = True,
    ):
        super().__init__()
        w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        r = models.resnet50(weights=w)
        self.backbone = nn.Sequential(
            r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3
        )
        self.channel_reduce = nn.Conv2d(1024, d_model, 1)
        self.d_model = d_model
        self.use_pos_embed = use_pos_embed
        if use_pos_embed:
            self.pos_embed = nn.Parameter(torch.randn(1, 196, d_model) * 0.02)
        else:
            self.register_parameter("pos_embed", None)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2048,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.channel_reduce(self.backbone(x))
        f = f.flatten(2).transpose(1, 2)  # (N, 196, 512)
        if self.pos_embed is not None:
            f = f + self.pos_embed
        f = self.transformer(f).mean(dim=1)
        return self.classifier(f)


MODEL_SPECS = {
    "custom_cnn": {"scope": "All layers trained from scratch", "family": "CNN"},
    "resnet18": {"scope": "ImageNet-1K; conv1..layer3 frozen; layer4 + fc fine-tuned", "family": "CNN"},
    "vgg16": {"scope": "ImageNet-1K; features frozen; classifier (FC layers) fine-tuned", "family": "CNN"},
    "efficientnet_b0": {"scope": "ImageNet-1K; features.0..7 frozen; features.8 + classifier fine-tuned", "family": "CNN"},
    "resnet50_last": {"scope": "ImageNet-1K; conv1..layer3 frozen; layer4 + fc fine-tuned", "family": "CNN"},
    "resnet50_matched": {"scope": "ImageNet-1K; all layers (conv1..layer4 + fc) fine-tuned", "family": "CNN"},
    "ablation_a": {"scope": "ImageNet-1K ResNet-50 conv1..layer3 fine-tuned + GAP + MLP(1024->256->2)", "family": "Ablation"},
    "ablation_b": {"scope": "ImageNet-1K ResNet-50 conv1..layer3 + 1x1 conv(1024->512) + GAP + MLP(512->256->2)", "family": "Ablation"},
    "cnn_vit": {"scope": "ImageNet-1K ResNet-50 conv1..layer3 + 1x1 proj + learned PE + 4L Transformer + MLP", "family": "Fusion"},
    "cnn_vit_nope": {"scope": "Same as cnn_vit without positional embedding", "family": "Ablation"},
    "deit_small": {"scope": "ImageNet-1K deit_small_patch16_224; all layers fine-tuned", "family": "Transformer"},
}


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "custom_cnn":
        return CustomCNN()
    if name == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=w)
        for pname, p in m.named_parameters():
            if "layer4" not in pname and "fc" not in pname:
                p.requires_grad = False
        m.fc = nn.Linear(512, 2)
        return m
    if name == "vgg16":
        w = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.vgg16(weights=w)
        for p in m.features.parameters():
            p.requires_grad = False
        m.classifier[6] = nn.Linear(4096, 2)
        return m
    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        for pname, p in m.named_parameters():
            if "features.8" not in pname and "classifier" not in pname:
                p.requires_grad = False
        m.classifier[1] = nn.Linear(1280, 2)
        return m
    if name == "resnet50_last":
        w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet50(weights=w)
        for pname, p in m.named_parameters():
            if "layer4" not in pname and "fc" not in pname:
                p.requires_grad = False
        m.fc = nn.Linear(2048, 2)
        return m
    if name == "resnet50_matched":
        w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(2048, 2)
        return m
    if name == "ablation_a":
        return AblationA(pretrained=pretrained)
    if name == "ablation_b":
        return AblationB(pretrained=pretrained)
    if name == "cnn_vit":
        return CNNViTFusion(pretrained=pretrained, use_pos_embed=True)
    if name == "cnn_vit_nope":
        return CNNViTFusion(pretrained=pretrained, use_pos_embed=False)
    if name == "deit_small":
        return timm.create_model("deit_small_patch16_224", pretrained=pretrained, num_classes=2)
    raise ValueError(f"Unknown model: {name}")


def verify_optimizer_coverage(model: nn.Module, optimizer: torch.optim.Optimizer) -> Tuple[int, int]:
    req_grad_ids = {id(p) for p in model.parameters() if p.requires_grad}
    opt_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert req_grad_ids == opt_ids, (
        f"Optimizer parameter mismatch! missing={len(req_grad_ids - opt_ids)}, "
        f"extra={len(opt_ids - req_grad_ids)}"
    )
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def snapshot_initial_params(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()}


def audit_updated_params(model: nn.Module, init_snapshot: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    total = 0
    trainable = 0
    updated_tensors = 0
    updated_elements = 0
    trainable_tensors = 0
    per_param_checks = {}

    for name, p in model.named_parameters():
        n_el = p.numel()
        total += n_el
        if p.requires_grad:
            trainable += n_el
            trainable_tensors += 1
        diff = torch.max(torch.abs(p.detach().cpu() - init_snapshot[name])).item()
        changed = diff > 0.0
        if changed:
            updated_tensors += 1
            updated_elements += n_el
        if any(k in name for k in ["pos_embed", "channel_reduce", "transformer.layers.0", "classifier", "fc"]):
            per_param_checks[name] = {
                "numel": n_el,
                "requires_grad": bool(p.requires_grad),
                "max_abs_diff": float(diff),
                "updated": bool(changed),
            }

    return {
        "total_params": total,
        "trainable_params": trainable,
        "updated_params": updated_elements,
        "trainable_tensors": trainable_tensors,
        "updated_tensors": updated_tensors,
        "all_trainable_updated": (updated_elements == trainable),
        "sample_module_checks": per_param_checks,
    }
