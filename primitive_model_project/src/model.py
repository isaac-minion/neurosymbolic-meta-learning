
import torch
import torch.nn as nn
import torch.nn.functional as F

class PrimitiveModel(nn.Module):
    def __init__(self):
        super(PrimitiveModel, self).__init__()
        # A simple model with one hidden layer
        self.layer1 = nn.Linear(2, 128)  # Input dimension is 2
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, 2)   # Output dimension is 2 (for 2 classes)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        return x
