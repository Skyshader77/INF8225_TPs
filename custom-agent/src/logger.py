import torch
from torch.utils.tensorboard import SummaryWriter

class Logger:
    def __init__(self, log_dir: str = 'runs/', enabled: bool = True):
        self.enabled = enabled
        self.writer = SummaryWriter(log_dir) if enabled else None
        if enabled:
            print(f'[TensorBoard] logging to {log_dir} -> tensorboard --logdir {log_dir}')

    def log_update(self, losses: dict, step: int):
        if not self.enabled:
            return
        self.writer.add_scalar('Loss/critic', losses['critic_loss'], step)
        self.writer.add_scalar('Loss/actor_loss', losses['actor_loss'], step)
        self.writer.add_scalar('Loss/alpha_loss', losses['alpha_loss'], step)
        self.writer.add_scalar('Entropy/alpha', losses['alpha'], step)

    def log_episode(self, ep_return, ep_length: int, episode: int):
        if not self.enabled:
            return
        self.writer.add_scalar('Episode/return', ep_return, episode)
        self.writer.add_scalar('Episode/length', ep_length, episode)

    def close(self):
        if self.enabled and self.writer:
            self.writer.close()
