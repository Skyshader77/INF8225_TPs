import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import json

from src.actor import Actor
from src.critic import Critic
from src.replay_buf import ReplayBuffer

class SACAgent:
    def __init__(self, obs_size: int, action_size: int, hidden_size: int = 256, device: str = None):
        self.gamma = 0.99
        self.tau = 0.005

        lr = 3e-4
        alpha = 0.2
        buffer_capacity = 1_000_000

        self.obs_size = obs_size
        self.action_size = action_size
        self.auto_entropy = True
        self._training = True

        self.device = torch.device(
            device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        )

        self.actor = Actor(obs_size, action_size, hidden_size).to(self.device)

        self.critic = Critic(obs_size, action_size, hidden_size).to(self.device)
        self.critic_target = Critic(obs_size, action_size, hidden_size).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr)

        if self.auto_entropy:
            self.target_entropy = -float(action_size)
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_opt = optim.Adam([self.log_alpha], lr=lr)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha

        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # if path:
        #     SACAgent._load_from_file(path)

    def eval(self):
        self._training = False
        self.actor.eval()
        self.critic.eval()

    @torch.no_grad()
    def select_action(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device) # need to remove unsqueeze to work with async envs
        if self._training:
            action, _, _ = self.actor.sample(obs_t)
        else:
            _, _, action = self.actor.sample(obs_t)
        return action.squeeze(0).cpu().numpy()

    def store(self, obs, action, reward, next_obs, done):
        self.replay_buffer.push(obs, action, reward, next_obs, done)

    def update(self, batch_size=256):
        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(batch_size, self.device)

        with torch.no_grad():
            next_actions, next_log_pi, _ = self.actor.sample(next_obs)
            q1_next, q2_next = self.critic_target(next_obs, next_actions)
            q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_pi  
            q_target = rewards + (1 - dones) * self.gamma * q_next

        q1, q2 = self.critic(obs, actions)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        new_actions, log_pi, _ = self.actor.sample(obs)
        q1_pi, q2_pi = self.critic(obs, new_actions)
        actor_loss = (self.alpha * log_pi - torch.min(q1_pi, q2_pi)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = torch.tensor(0.0)
        if self.auto_entropy:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            self.alpha = self.log_alpha.exp().item()

        for param, target_param in zip(
            self.critic.parameters(), self.critic_target.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha_loss': alpha_loss.item(),
            'alpha': self.alpha,
        }


    def save(self, path: str):
        metadata = {
            'env': 'TODO',
            'reward': 0,
            'hyperparams': 0
        }

        path = f'models/{path}/'
        meta_path = path + 'metadata.json'

        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

    def _load_from_file(path):
        path = f'models/{path}/'
        meta_path = path + 'metadata.json'
        if not os.path.exists(meta_path):
            print(f"No model metadata found at {meta_path}.")
            return

        with open(meta_path) as f:
            metadata = json.load(f)

        weights_path = path + 'weights.dtfs'
        if not os.path.exists(weights_path):
            print(f"No model weights found at {weights_path}.")
            return

        #with open(weights_path) as f:
        #    weights = json.load(f)
