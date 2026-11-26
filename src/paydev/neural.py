"""Small fully connected fraud classifier and batched CPU inference."""
import numpy as np
import torch
from torch import nn


class FraudMLP(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(),
                                    nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def predict_scores(model, matrix, batch_size=65536):
    """Return fraud probabilities, preserving row order, without gradients."""
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(matrix[start:start + batch_size], dtype=np.float32))
            out.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(out)
