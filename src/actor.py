import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

class Actor(nn.Module):
    LOG_HEAD_MIN = -20
    LOG_HEAD_MAX = 20
    EPSILON = 1e-6
    
    def __init__(self, obs_size: int, action_size: int, hidden_size: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_size, action_size)
        self.log_std_head = nn.Linear(hidden_size, action_size)

        self.log_2 = torch.log(torch.tensor(2.0))

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.LOG_HEAD_MIN, self.LOG_HEAD_MAX)
        return mean, log_std

    def sample(self, obs: torch.Tensor):
        mean, log_std = self(obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        x_t = dist.rsample()
        action = torch.tanh(x_t)

        log_prob = dist.log_prob(x_t)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        log_prob -= (
            2 * (self.log_2 - x_t - F.softplus(-2 * x_t))
        ).sum(dim=-1, keepdim=True)

        deterministic_action = torch.tanh(mean)
        return action, log_prob, deterministic_action
