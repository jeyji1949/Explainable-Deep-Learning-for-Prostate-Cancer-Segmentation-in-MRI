"""The 3 models we compare. Each takes (B, C, H, W) and returns (B, 1, H, W) logits."""


def build_model(name: str, in_channels: int = 3, pretrained: bool = True):
    weights = "imagenet" if pretrained else None
    if name in ("unet", "deeplabv3plus"):
        import segmentation_models_pytorch as smp

        cls = smp.Unet if name == "unet" else smp.DeepLabV3Plus
        return cls("resnet34", encoder_weights=weights, in_channels=in_channels, classes=1)
    if name == "attention_unet":
        # Trained from scratch (no pretrained encoder)
        from src.attention_unet import AttentionUNet

        return AttentionUNet(in_channels=in_channels)
    raise ValueError(f"Unknown model: {name}")
