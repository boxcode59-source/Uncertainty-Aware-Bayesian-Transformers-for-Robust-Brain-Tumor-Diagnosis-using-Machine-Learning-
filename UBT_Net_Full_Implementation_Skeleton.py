
"""
UBT-Net: Uncertainty-Aware Bayesian Transformer for Brain Tumor Diagnosis
Research-oriented implementation skeleton based on the uploaded paper.

Modules:
1. MPAC  - MRI Preprocessing and Artifact Correction
2. HMBFL - Hierarchical Multi-Scale Brain Feature Learning
3. UBT-Net
4. BTRL
5. CRBO
6. EDSC-Net
7. CCDE
8. ECV
9. Training / Validation / Testing Pipeline

NOTE:
This is an implementation skeleton because the paper does not provide all
architectural hyperparameters and exact layer definitions.
"""

import os
import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =====================================================
# CONFIG
# =====================================================

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4

DATASET_PATH = "./BR35H"


# =====================================================
# DATASET
# =====================================================

class BrainTumorDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []

        yes_dir = os.path.join(root_dir, "yes")
        no_dir = os.path.join(root_dir, "no")

        for f in os.listdir(yes_dir):
            self.samples.append((os.path.join(yes_dir, f), 1))

        for f in os.listdir(no_dir):
            self.samples.append((os.path.join(no_dir, f), 0))

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        img = Image.open(path).convert("L")
        img = self.transform(img)

        return img, label


# =====================================================
# MPAC
# =====================================================

class MPAC(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


# =====================================================
# HMBFL
# =====================================================

class HMBFL(nn.Module):

    def __init__(self):
        super().__init__()

        self.local = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.regional = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.global_conv = nn.Conv2d(64, 128, 3, padding=1)

    def forward(self, x):

        local_feat = self.local(x)

        regional_feat = self.regional(local_feat)

        global_feat = self.global_conv(regional_feat)

        return global_feat


# =====================================================
# UBT-NET
# =====================================================

class BayesianEmbedding(nn.Module):

    def __init__(self, dim):
        super().__init__()

        self.mu = nn.Linear(dim, dim)
        self.logvar = nn.Linear(dim, dim)

    def forward(self, x):

        mu = self.mu(x)

        logvar = self.logvar(x)

        std = torch.exp(0.5 * logvar)

        eps = torch.randn_like(std)

        z = mu + eps * std

        return z, mu, logvar


class UBTNet(nn.Module):

    def __init__(self, embed_dim=128):

        super().__init__()

        self.embedding = BayesianEmbedding(embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4
        )

    def forward(self, x):

        b, c, h, w = x.shape

        x = x.flatten(2).transpose(1, 2)

        x, mu, logvar = self.embedding(x)

        x = self.transformer(x)

        return x, mu, logvar


# =====================================================
# BTRL
# =====================================================

class BTRL(nn.Module):

    def __init__(self, dim=128):
        super().__init__()

        self.fc = nn.Linear(dim, dim)

    def forward(self, x):

        x = self.fc(x)

        x = F.normalize(x, dim=-1)

        return x


# =====================================================
# CRBO LOSS
# =====================================================

class CRBOLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):

        ce = F.cross_entropy(logits, targets)

        probs = torch.softmax(logits, dim=1)

        confidence = probs.max(dim=1)[0].mean()

        uncertainty = 1.0 - confidence

        loss = ce + 0.1 * uncertainty

        return loss


# =====================================================
# EDSC-NET
# =====================================================

class EDSCNet(nn.Module):

    def __init__(self, dim=128):

        super().__init__()

        self.attn = nn.MultiheadAttention(
            dim,
            8,
            batch_first=True
        )

        self.fc = nn.Linear(dim, 2)

    def forward(self, x):

        x, _ = self.attn(x, x, x)

        x = x.mean(dim=1)

        logits = self.fc(x)

        return logits


# =====================================================
# CCDE
# =====================================================

class CCDE:

    def decision(self, prob):

        if prob > 0.85:
            return "High Confidence"

        elif prob > 0.60:
            return "Moderate Confidence"

        return "Low Confidence"


# =====================================================
# COMPLETE MODEL
# =====================================================

class FullUBTFramework(nn.Module):

    def __init__(self):

        super().__init__()

        self.mpac = MPAC()

        self.hmbfl = HMBFL()

        self.ubt = UBTNet()

        self.btrl = BTRL()

        self.edsc = EDSCNet()

    def forward(self, x):

        x = self.mpac(x)

        x = self.hmbfl(x)

        x, mu, logvar = self.ubt(x)

        x = self.btrl(x)

        logits = self.edsc(x)

        return logits, mu, logvar


# =====================================================
# TRAINING
# =====================================================

def train_one_epoch(model, loader, optimizer, criterion, device):

    model.train()

    total_loss = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits, mu, logvar = model(images)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# =====================================================
# EVALUATION
# =====================================================

def evaluate(model, loader, device):

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            logits, _, _ = model(images)

            pred = logits.argmax(1).cpu().numpy()

            y_pred.extend(pred)
            y_true.extend(labels.numpy())

    acc = accuracy_score(y_true, y_pred)
    pre = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("Accuracy :", acc)
    print("Precision:", pre)
    print("Recall   :", rec)
    print("F1 Score :", f1)


# =====================================================
# MAIN
# =====================================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dataset = BrainTumorDataset(DATASET_PATH)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = FullUBTFramework().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    criterion = CRBOLoss()

    for epoch in range(EPOCHS):

        loss = train_one_epoch(
            model,
            loader,
            optimizer,
            criterion,
            device
        )

        print(f"Epoch {epoch+1}: {loss:.4f}")

    evaluate(model, loader, device)


if __name__ == "__main__":
    main()
