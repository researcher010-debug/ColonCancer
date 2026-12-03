import torch
import torch.nn as nn
from torchvision import models

class VisionTransformerExtractor(nn.Module):
    def __init__(self, image_size=224, patch_size=16, embed_dim=128, num_heads=4, num_layers=4, dropout=0.1):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4, dropout=dropout, batch_first=True, activation="gelu", norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.spatial_conv = nn.Sequential(nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(embed_dim), nn.AdaptiveAvgPool2d(1))
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x):
        x = self.patch_embedding(x).flatten(2).transpose(1, 2)
        cls_token = self.class_token.expand(x.size(0), -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.transformer(x + self.position_embedding)
        global_features = self.norm(x[:, 0])
        spatial_features = x[:, 1:].transpose(1, 2).reshape(x.size(0), -1, 14, 14)
        spatial_features = self.spatial_conv(spatial_features).flatten(1)
        return global_features + spatial_features

class ResNet50Extractor(nn.Module):
    def __init__(self, pretrained=True, freeze_backbone=False):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.output_dim = 2048
        if freeze_backbone:
            for parameter in self.features.parameters():
                parameter.requires_grad = False

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)

class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden_channels = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels, hidden_channels), nn.ReLU(inplace=True), nn.Linear(hidden_channels, channels), nn.Sigmoid())

    def forward(self, x):
        batch, channels, _, _ = x.size()
        weights = self.fc(self.pool(x).view(batch, channels)).view(batch, channels, 1, 1)
        return x * weights

class SEDenseNetExtractor(nn.Module):
    def __init__(self, pretrained=True, freeze_backbone=False):
        super().__init__()
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.densenet121(weights=weights)
        self.features = backbone.features
        self.se = SqueezeExcitation(1024)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.output_dim = 1024
        if freeze_backbone:
            for parameter in self.features.parameters():
                parameter.requires_grad = False

    def forward(self, x):
        x = self.features(x)
        x = torch.relu(x, inplace=True)
        x = self.se(x)
        return self.pool(x).flatten(1)

class MultiModalFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True, freeze_backbone=False):
        super().__init__()
        self.vit = VisionTransformerExtractor(image_size=224, patch_size=16, embed_dim=128, num_heads=4, num_layers=4)
        self.resnet = ResNet50Extractor(pretrained=pretrained, freeze_backbone=freeze_backbone)
        self.sedensenet = SEDenseNetExtractor(pretrained=pretrained, freeze_backbone=freeze_backbone)
        self.output_dim = 128 + 2048 + 1024

    def forward(self, x):
        vit_features = self.vit(x)
        resnet_features = self.resnet(x)
        sedensenet_features = self.sedensenet(x)
        fused_features = torch.cat((vit_features, resnet_features, sedensenet_features), dim=1)
        return {
            "vit_features": vit_features,
            "resnet_features": resnet_features,
            "sedensenet_features": sedensenet_features,
            "fused_features": fused_features
        }