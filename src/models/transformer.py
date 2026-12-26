import timm
import torch.nn as nn


# Data-efficient ViT backbone sized for small medical imaging datasets (~5.5M params).
class DeiTTinyClassifier(nn.Module):
    def __init__(self, pretrained=True, drop_rate=0.2):
        super().__init__()
        self.model = timm.create_model(
            "deit_tiny_patch16_224",
            pretrained=pretrained,
            num_classes=2,
            drop_rate=drop_rate,
        )

    def freeze_backbone(self):
        for name, p in self.model.named_parameters():
            p.requires_grad = name.startswith("head")

    def unfreeze_backbone(self):
        for p in self.model.parameters():
            p.requires_grad = True

    def forward(self, x):
        return self.model(x)
