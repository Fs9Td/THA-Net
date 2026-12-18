"""Persistence-Gated Trace Decoding (PGTD)."""

import torch
import torch.nn as nn


class PersistenceGatedTraceDecoding(nn.Module):
    def __init__(self, channels, hidden=64, persistence_exponent=1.5):
        super().__init__()
        self.persistence_exponent = float(persistence_exponent)
        self.trace_score = nn.Sequential(
            nn.Linear(channels * 2 + 1, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.persistence_score = nn.Sequential(
            nn.Linear(channels * 2 + 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.decode = nn.Sequential(
            nn.Linear(channels * 3, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels),
        )

    def forward(self, features, trace_descriptor, trace_gate, prior, activity):
        trace_score = self.trace_score(torch.cat((features, trace_descriptor, trace_gate), dim=1)).squeeze(1).float()
        persistence = torch.sigmoid(
            self.persistence_score(
                torch.cat((features, prior, 1.0 - trace_gate, activity[:, None]), dim=1)
            ).float()
        ).squeeze(1)
        eta = (1.0 - persistence).pow(self.persistence_exponent)
        probability = torch.sigmoid(trace_score) * eta
        decoded = self.decode(
            torch.cat((features, eta[:, None] * trace_descriptor, persistence[:, None] * prior), dim=1)
        )
        return {
            "features": decoded,
            "probability": probability[:, None],
            "trace_score": trace_score[:, None],
            "persistence": persistence[:, None],
            "reliability": eta[:, None],
        }
