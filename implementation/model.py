import math
import torch
from torch import nn

class SRCNN(nn.Module):
    def __init__(self) -> None:
        super(SRCNN, self).__init__()
        
        # Feature extraction layers (3 Conv2d)
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, (9, 9), (1, 1), (4, 4)),
            nn.ReLU(True),
            nn.Conv2d(64, 64, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True),
            nn.Conv2d(64, 64, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True)
        )

        # Mapping layers (3 Conv2d)
        self.map = nn.Sequential(
            nn.Conv2d(64, 32, (5, 5), (1, 1), (2, 2)),
            nn.ReLU(True),
            nn.Conv2d(32, 32, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True),
            nn.Conv2d(32, 32, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True)
        )

        # Extra layers (3 Conv2d)
        self.extra = nn.Sequential(
            nn.Conv2d(32, 16, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True),
            nn.Conv2d(16, 16, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True),
            nn.Conv2d(16, 16, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True)
        )

        # Reconstruction layers (2 Conv2d)
        self.reconstruction = nn.Sequential(
            nn.Conv2d(16, 16, (3, 3), (1, 1), (1, 1)),  
            nn.ReLU(True),
            nn.Conv2d(16, 1, (5, 5), (1, 1), (2, 2))   
        )


        # Initialize weights
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        out = self.map(out)
        out = self.extra(out)
        out = self.reconstruction(out)
        return out

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight.data, 0.0, math.sqrt(2 / (module.out_channels * module.weight.data[0][0].numel())))
                nn.init.zeros_(module.bias.data)

