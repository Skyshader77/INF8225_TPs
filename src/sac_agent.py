import os
import json

class SACAgent:
    def __init__(self, path=None):
        if path:
            SACAgent._load_from_file(path)

    def eval(self):
        pass

    def select_action(self, obs, deterministic=False):
        return 0

    def store(self, obs):
        pass

    def update(self):
        pass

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
