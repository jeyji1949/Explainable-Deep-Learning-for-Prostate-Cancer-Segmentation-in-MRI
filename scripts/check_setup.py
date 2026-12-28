"""Check the GPU and run one forward/backward pass for each model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.models import build_model

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU (no GPU found)")

for name in ["unet", "attention_unet", "deeplabv3plus"]:
    model = build_model(name, pretrained=False).to(device)
    x = torch.randn(4, 3, 256, 256, device=device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device_type=device, enabled=device == "cuda"):
        out = model(x)
        loss = out.mean()
    loss.backward()
    mem = f", peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if device == "cuda" else ""
    print(f"{name}: output {tuple(out.shape)}{mem}")
    del model, x, out, loss
