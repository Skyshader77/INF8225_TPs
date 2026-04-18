

import numpy as np
import gymnasium as gym
from gymnasium import spaces

class PusherGoalWrapper(gym.Wrapper):
    OBJ_SLICE    = slice(17, 20)
    TARGET_SLICE = slice(20, 23)
    TIP_SLICE    = slice(14, 17)

    def __init__(self, env: gym.Env):
        super().__init__(env)
        obs_low  = env.observation_space.low
        obs_high = env.observation_space.high
        goal_low  = np.full(3, -np.inf, dtype=np.float32)
        goal_high = np.full(3,  np.inf, dtype=np.float32)

        self.observation_space = spaces.Dict({
            "observation":   spaces.Box(obs_low, obs_high, dtype=np.float32),
            "achieved_goal": spaces.Box(goal_low, goal_high, dtype=np.float32),
            "desired_goal":  spaces.Box(goal_low, goal_high, dtype=np.float32),
        })

    def _split_obs(self, flat_obs):
        obj_pos = flat_obs[self.OBJ_SLICE].astype(np.float32)
        tip_pos = flat_obs[self.TIP_SLICE].astype(np.float32)
        target  = flat_obs[self.TARGET_SLICE].astype(np.float32)
        # achieved/desired are purely object→target (3-D, stable in the buffer).
        # Fingertip distance enters via compute_reward using the full observation.
        return flat_obs.astype(np.float32), obj_pos, target, tip_pos

    def _dict_obs(self, flat_obs):
        obs, obj_pos, target, _ = self._split_obs(flat_obs)
        return {"observation": obs,
                "achieved_goal": obj_pos,
                "desired_goal":  target}

    def reset(self, **kwargs):
        flat_obs, info = self.env.reset(**kwargs)
        return self._dict_obs(flat_obs), info

    def step(self, action):
        flat_obs, _, terminated, truncated, info = self.env.step(action)
        obs, obj_pos, target, tip_pos = self._split_obs(flat_obs)

        # Store tip_pos in info so compute_reward can use it for real transitions.
        # For HER relabelled transitions compute_reward only gets achieved/desired,
        # so fingertip distance is omitted there — this is intentional and keeps
        # HER goals valid (object position is fixed at relabel time, tip is not).
        info["tip_pos"] = tip_pos
        reward = self.compute_reward(obj_pos, target, info)

        dict_obs = {"observation": obs,
                    "achieved_goal": obj_pos,
                    "desired_goal":  target}
        return dict_obs, reward, terminated, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        dist_obj = np.linalg.norm(achieved_goal - desired_goal, axis=-1)

        # Add fingertip→object only when tip_pos is available (real transitions).
        # HER calls this without info["tip_pos"], so it gets pure object distance.
        if isinstance(info, dict) and "tip_pos" in info:
            tip_pos = info["tip_pos"]
            obj_pos = achieved_goal
            dist_tip = np.linalg.norm(tip_pos - obj_pos, axis=-1)
            return -(dist_obj + 0.5 * dist_tip)   # fingertip term weighted down

        return -dist_obj