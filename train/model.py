from torch import nn


class EmotionCNN(nn.Module):
    """Four randomly initialized classes; input is N × 1 × 32 × 32."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5), nn.ReLU(), nn.AvgPool2d(2),   # 6 × 14 × 14
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.AvgPool2d(2),  # 16 × 5 × 5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(400, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 4),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
