import torch
import torch.nn as nn
from torchvision import models

from src.models.cbam import CBAM


class ResNet34CBAMMultiTask(nn.Module):
    def __init__(self, pretrained=True, dropout=0.3):
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        backbone = models.resnet34(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.cbam = CBAM(512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(512, 2)

        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(256 + 256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128 + 128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=4)
        self.dec4 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, kernel_size=1),
        )

    def backbone_modules(self):
        return (self.stem, self.layer1, self.layer2, self.layer3, self.layer4)

    def freeze_backbone(self):
        for m in self.backbone_modules():
            for p in m.parameters():
                p.requires_grad = False

    def unfreeze_backbone(self):
        for m in self.backbone_modules():
            for p in m.parameters():
                p.requires_grad = True

# Expose pooled 512-dim CBAM embeddings for training the lightweight MLP baseline.
    def extract_features(self, x):
        s = self.stem(x)
        l1 = self.layer1(s)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        refined = self.cbam(l4)
        return torch.flatten(self.avgpool(refined), 1)

    def forward(self, x):
        s = self.stem(x)
        l1 = self.layer1(s)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)

        refined = self.cbam(l4)
        pooled = torch.flatten(self.avgpool(refined), 1)
        class_out = self.classifier(self.drop(pooled))

# U-Net skip decoder predicting 2 segmentation channels: optic disc and optic cup.
        d1 = self.dec1(torch.cat([self.up1(refined), l3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), l2], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d2), l1], dim=1))
        seg_out = self.dec4(self.up4(d3))

        return class_out, seg_out
