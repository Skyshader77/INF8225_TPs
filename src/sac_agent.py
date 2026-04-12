import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import math

from src.actor import Actor
from src.critic import Critic
from src.replay_buf import ReplayBuffer

class SACAgent:
    def __init__(self, obs_size: int, action_size: int, 
                 hidden_size: int = 256, 
                 lr: float = 3e-4,
                 buffer_capacity: int = 1_000_000,
                 gamma: float = 0.99,
                 tau: float = 0.005,
                 alpha: float = 0.2,
                 min_alpha: float = 0.08,
                 auto_entropy: bool = True,
                 device: str = None):

        self.obs_size = obs_size
        self.action_size = action_size
        self.gamma = gamma
        self.tau = tau
        self.auto_entropy = auto_entropy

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

        self.min_alpha = min_alpha

        if self.auto_entropy:
            self.target_entropy = -float(action_size) * 2
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_opt = optim.Adam([self.log_alpha], lr=lr / 2)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha

        self.replay_buffer = ReplayBuffer(buffer_capacity)

    def eval(self):
        self._training = False
        self.actor.eval()
        self.critic.eval()

    @torch.no_grad()
    def select_action(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.FloatTensor(obs).to(self.device)
        if obs_t.dim() == 1:
            obs_t = obs_t.unsqueeze(0)
            batched = False
        else:
            batched = True

        if self._training:
            action, _, _ = self.actor.sample(obs_t)
        else:
            _, _, action = self.actor.sample(obs_t)
        action = action.cpu().numpy()
        return action if batched else action.squeeze(0)

    def store(self, obs, action, reward, next_obs, done):
        self.replay_buffer.push(obs, action, reward, next_obs, done)

    def update(self, batch_size: int = 256):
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
            self.alpha = max(self.log_alpha.exp().item(), self.min_alpha)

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
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
            'critic_opt': self.critic_opt.state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.critic_target.load_state_dict(ckpt['critic_target'])
        self.actor_opt.load_state_dict(ckpt['actor_opt'])
        self.critic_opt.load_state_dict(ckpt['critic_opt'])
