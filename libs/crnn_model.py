import os

import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from libs.loglib import capture_message

torch.backends.mkldnn.enabled = False  # отключить если нужно
os.environ["NNPACK_ENABLE"] = "0"
torch._C._set_nnpack_enabled(False)
torch.set_num_threads(1)


IMG_HEIGHT = 32
IMG_WIDTH = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class CRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
        )
        self.rnn = nn.LSTM(512 * 2, 256, bidirectional=True, num_layers=2, batch_first=True, dropout=0.1)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.cnn(x)
        b, c, h, w = x.size()
        x = x.reshape(b, c * h, w).permute(0, 2, 1)
        x, _ = self.rnn(x)
        x = self.classifier(x)
        return nn.functional.log_softmax(x.permute(1, 0, 2), dim=2)


def load_crnn(model_path):
    capture_message("info", f"Загрузка CRNN модели: {model_path}")
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)

    char_to_idx = checkpoint["char_to_idx"]
    idx_to_char = {int(v): k for k, v in char_to_idx.items()}
    num_classes = checkpoint["num_classes"]

    model = CRNN(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    capture_message("info", f"CRNN загружена: acc={checkpoint.get('accuracy', '?')}")
    return model, idx_to_char


def preprocess_plate(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray


def predict_plate(model, img, idx_to_char):
    processed = preprocess_plate(img)
    pil_img = Image.fromarray(processed).convert("L")
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)

    pred_indices = output.argmax(dim=2).cpu().numpy().flatten()

    result = []
    prev_idx = -1
    for idx in pred_indices:
        if idx != 0 and idx != prev_idx and idx in idx_to_char:
            result.append(idx_to_char[idx])
        prev_idx = idx

    return "".join(result)
