import torch
import torch.nn as nn

class Critic(nn.Module):
    def __init__(self, obs_size: int, action_size: int, hidden_size: int = 256):
        super().__init__()
        def make_q():
            return nn.Sequential(
                nn.Linear(obs_size + action_size, hidden_size), nn.ReLU(),
                nn.Linear(hidden_size, hidden_size), nn.ReLU(),
                nn.Linear(hidden_size, 1)
            )

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x), self.q2(x)
