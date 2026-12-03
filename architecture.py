import torch
import torch.nn as nn
from feature_extraction import MultiModalFeatureExtractor

class Autoencoder(nn.Module):
    def __init__(self, input_dim=3200, latent_dim=512, dropout=0.5):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, latent_dim),
            nn.ReLU(inplace=True)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2048, input_dim)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return latent, reconstruction

class AELSTMClassifier(nn.Module):
    def __init__(self, latent_dim=512, hidden_dim=128, num_layers=1, num_classes=2, dropout=0.5):
        super().__init__()
        self.sequence_length = 8
        self.input_dim = latent_dim // self.sequence_length
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, latent):
        sequence = latent.reshape(latent.size(0), self.sequence_length, self.input_dim)
        sequence_output, (hidden_state, _) = self.lstm(sequence)
        features = self.dropout(hidden_state[-1])
        logits = self.classifier(features)
        probabilities = torch.softmax(logits, dim=1)
        return logits, probabilities

class C3DVS_MFFCCD(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=False, dropout=0.5):
        super().__init__()
        self.feature_extractor = MultiModalFeatureExtractor(
            pretrained=pretrained,
            freeze_backbone=freeze_backbone
        )
        self.autoencoder = Autoencoder(
            input_dim=self.feature_extractor.output_dim,
            latent_dim=512,
            dropout=dropout
        )
        self.classifier = AELSTMClassifier(
            latent_dim=512,
            hidden_dim=128,
            num_layers=1,
            num_classes=num_classes,
            dropout=dropout
        )
        self.reconstruction_loss = nn.MSELoss()

    def forward(self, x):
        feature_outputs = self.feature_extractor(x)
        fused_features = feature_outputs["fused_features"]
        latent, reconstruction = self.autoencoder(fused_features)
        logits, probabilities = self.classifier(latent)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "latent": latent,
            "reconstruction": reconstruction,
            "fused_features": fused_features,
            "feature_outputs": feature_outputs
        }

    def compute_loss(self, outputs, labels, reconstruction_weight=1.0):
        classification_loss = nn.CrossEntropyLoss()(outputs["logits"], labels)
        reconstruction_loss = self.reconstruction_loss(
            outputs["reconstruction"],
            outputs["fused_features"].detach()
        )
        total_loss = classification_loss + reconstruction_weight * reconstruction_loss
        return {
            "total_loss": total_loss,
            "classification_loss": classification_loss,
            "reconstruction_loss": reconstruction_loss
        }

def reset_random(seed=42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)