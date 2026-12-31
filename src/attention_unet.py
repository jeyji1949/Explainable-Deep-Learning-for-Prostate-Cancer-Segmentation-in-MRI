"""Small 2D Attention U-Net (Oktay et al., 2018), trained from scratch."""
import torch
from torch import nn
import torch.nn.functional as F


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class AttentionGate(nn.Module):
    def __init__(self, c_skip, c_gate):
        super().__init__()
        mid = c_skip // 2
        self.theta = nn.Conv2d(c_skip, mid, 1)
        self.phi = nn.Conv2d(c_gate, mid, 1)
        self.psi = nn.Conv2d(mid, 1, 1)

    def forward(self, skip, gate):
        attention = torch.sigmoid(self.psi(F.relu(self.theta(skip) + self.phi(gate))))
        return skip * attention


class AttentionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, channels=(32, 64, 128, 256, 512)):
        super().__init__()
        self.encoders = nn.ModuleList()
        c_prev = in_channels
        for c in channels:
            self.encoders.append(conv_block(c_prev, c))
            c_prev = c
        self.ups, self.gates, self.decoders = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for c in reversed(channels[:-1]):
            self.ups.append(nn.ConvTranspose2d(c * 2, c, 2, stride=2))
            self.gates.append(AttentionGate(c, c))
            self.decoders.append(conv_block(c * 2, c))
        self.head = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for i, encoder in enumerate(self.encoders):
            if i:
                x = F.max_pool2d(x, 2)
            x = encoder(x)
            skips.append(x)
        for up, gate, decoder, skip in zip(self.ups, self.gates, self.decoders, reversed(skips[:-1])):
            x = up(x)
            x = decoder(torch.cat([gate(skip, x), x], dim=1))
        return self.head(x)
