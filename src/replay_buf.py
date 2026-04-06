import torch
import numpy as np
from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity: int = 1_000_000):
        self._buf = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done):
        self._buf.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int, device: torch.device):
        batch = random.sample(self._buf, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        to = lambda x: torch.FloatTensor(np.array(x)).to(device)
        return to(obs), to(actions), to(rewards).unsqueeze(1), to(next_obs), to(dones).unsqueeze(1)

    def __len__(self):
        return len(self._buf)
