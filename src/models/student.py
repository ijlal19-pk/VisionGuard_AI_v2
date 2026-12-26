import torch
import torch.nn as nn
from torchvision import models

from src.models.cbam import CBAM


# EfficientNet-B0 encoder paired with bottleneck CBAM and lightweight skip decoder.
class EfficientNetB0CBAMMultiTask(nn.Module):
    def __init__(self, pretrained=True, dropout=0.3):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        self.features = backbone.features
        self.cbam = CBAM(1280)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(1280, 2)

        self.up1 = nn.ConvTranspose2d(1280, 256, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(256 + 112, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(64 + 40, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(32 + 24, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.up4 = nn.ConvTranspose2d(32, 16, kernel_size=4, stride=4)
        self.dec4 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1),
        )

    def freeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = True

    def forward(self, x):
        x0 = self.features[1](self.features[0](x))
        x2 = self.features[2](x0)
        x3 = self.features[3](x2)
        x4 = self.features[4](x3)
        x5 = self.features[5](x4)
        x6 = self.features[6](x5)
        x7 = self.features[7](x6)
        x8 = self.features[8](x7)

        refined = self.cbam(x8)
        pooled = torch.flatten(self.avgpool(refined), 1)
        class_out = self.classifier(self.drop(pooled))

        d1 = self.dec1(torch.cat([self.up1(refined), x5], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), x3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d2), x2], dim=1))
        seg_out = self.dec4(self.up4(d3))

        return class_out, seg_out
