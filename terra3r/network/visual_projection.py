"""Visual anchors projected from frozen, pre-interaction DINO features."""
from torch import nn


class VisualProjection(nn.Module):
    def __init__(self, input_dim=768, output_dim=256):
        super().__init__()
        self.uav = nn.Linear(input_dim, output_dim)
        self.satellite = nn.Linear(input_dim, output_dim)

    def forward(self, uav, satellite):
        return self.uav(uav.float()), self.satellite(satellite.float())
