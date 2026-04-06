import argparse
import gymnasium as gym
import time

from src.sac_agent import SACAgent

MODEL_PATH = 'models/abc/'
GYM_ENV = 'InvertedDoublePendulum-v5'
NUM_EPISODES = 100 #5
LOG_FREQ = 100

parser = argparse.ArgumentParser(description="Training script for SAC with Mujoco")

parser.add_argument("--model", type=str, required=True, help="Name of the folder to load the model from (will be /models/MODEL)")
args = parser.parse_args()

algo = SACAgent(args.model)
algo.eval() # turns off training

env = gym.make(GYM_ENV, render_mode="human")


for episode in range(NUM_EPISODES):
    obs, _ = env.reset()
    episode_reward = 0
    done = False

    while not done:
        #action = algo.select_action(obs, deterministic=True)
        action = env.action_space.sample()

        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward

        time.sleep(0.01)

    print(f"Episode {episode} | Reward: {episode_reward:.1f}")

env.close()

