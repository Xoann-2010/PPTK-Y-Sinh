import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))

import torch
from dataset import prepare_preprocessed_cache, CSXADataset
from models import CervicalCobbRegressor

def main():
    full_csv = os.path.join(BASE_DIR, "data", "processed", "full_dataset.csv")
    train_csv = os.path.join(BASE_DIR, "data", "processed", "train.csv")
    img_dir = os.path.join(BASE_DIR, "data", "raw", "datasets-PNG", "datasets-PNG")
    cache_dir = os.path.join(BASE_DIR, "data", "raw", "cache_384_clahe")

    prepare_preprocessed_cache(full_csv, img_dir, cache_dir, img_size=384, use_clahe=True)
    ds = CSXADataset(train_csv, img_dir, img_size=384, is_train=True, use_clahe=True, cache_dir=cache_dir)
    x, y, meta = ds[0]
    print(f"[SMOKE TEST] Sample tensor: {x.shape}, dtype: {x.dtype}, target: {y.item():.2f}°, meta: {meta}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for bb in ["resnet18", "resnet34"]:
        model = CervicalCobbRegressor(backbone_name=bb, pretrained=True).to(device)
        out = model(x.unsqueeze(0).to(device))
        print(f"[SMOKE TEST] {bb} CUDA forward pass OK! Output={out.item():.3f}°")

if __name__ == "__main__":
    main()
