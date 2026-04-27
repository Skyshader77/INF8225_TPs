from collections import deque
import os, time, argparse
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import gymnasium as gym
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PLOT_WINDOW = 500
PLOT_EVERY  = 60

def extract_metrics_locomotion(env, action, cumulative_reward):
    if isinstance(env, VecNormalize):
        env = env.venv.envs[0].unwrapped
    else:
        env = env.envs[0].unwrapped

    d    = env.unwrapped.data
    m    = env.unwrapped.model

    forward_vel  = float(d.body("torso").cvel[3])
    ctrl_cost    = float(np.sum(np.square(action)))
    contact_cost = 0.0
    if d.cfrc_ext is not None and len(d.cfrc_ext) > 0:
        contact_cost = min(float(np.sum(np.square(d.cfrc_ext))), 1.0)

    return {
        "reward":       float(cumulative_reward),
        "forward_vel":  forward_vel,
        "ctrl_cost":    ctrl_cost,
        "contact_cost": contact_cost,
    }

def extract_metrics_pendulum(env, action, cumulative_reward):
    if isinstance(env, VecNormalize):
        env = env.venv.envs[0].unwrapped
    else:
        env = env.envs[0].unwrapped

    d = env.unwrapped.data

    pole1_angle  = float(d.qpos[1])
    pole2_angle  = float(d.qpos[2])
    pole1_vel    = float(d.qvel[1])
    pole2_vel    = float(d.qvel[2])
    cart_pos     = float(d.qpos[0])
    cart_vel     = float(d.qvel[0])
    pole1_upright = float(np.cos(pole1_angle))   # 1.0 = perfectly upright
    pole2_upright = float(np.cos(pole2_angle))
    ctrl_cost    = float(np.sum(np.square(action)))

    return {
        "reward":         float(cumulative_reward),
        "cart_pos":       cart_pos,
        "cart_vel":       cart_vel,
        "pole1_angle":    pole1_angle,
        "pole2_angle":    pole2_angle,
        "pole1_vel":      pole1_vel,
        "pole2_vel":      pole2_vel,
        "pole1_upright":  pole1_upright,
        "pole2_upright":  pole2_upright,
        "ctrl_cost":      ctrl_cost,
    }

_METRIC_REGISTRY = {
    "pendulum": extract_metrics_pendulum,
    "inverteddoublependulum": extract_metrics_pendulum,
    "invertedpendulum": extract_metrics_pendulum,
}

def get_extractor(env_id: str):
    key = env_id.lower().replace("-", "").replace("_", "")
    for pattern, fn in _METRIC_REGISTRY.items():
        if pattern in key:
            return fn
    return extract_metrics_locomotion

# ─────────────────────────────────────────────────────────────────────────────
# Color palette — cycles automatically for any number of keys
# ─────────────────────────────────────────────────────────────────────────────
_PALETTE = [
    "#4fc3f7", "#81c784", "#ffb74d", "#ce93d8", "#f48fb1",
    "#80cbc4", "#a5d6a7", "#ef9a9a", "#ffe082", "#ff8a65",
    "#b39ddb", "#4dd0e1", "#dce775", "#ff8a65", "#90caf9",
]

def _color(i):
    return _PALETTE[i % len(_PALETTE)]


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard — fully generic, panels built from metric keys
# ─────────────────────────────────────────────────────────────────────────────
def _style_ax(ax, title):
    ax.set_facecolor("#1a1d27")
    ax.set_title(title, color="white", fontsize=8, pad=4)
    ax.tick_params(colors="gray", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.grid(True, color="#2a2d3a", linewidth=0.5)

def make_dashboard(env_id: str, metric_keys: list[str]):
    n     = len(metric_keys)
    ncols = 2
    nrows = (n + 1) // ncols

    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(10, 3 * nrows))
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle(f"{env_id} — Live Dashboard", color="white", fontsize=12)

    axes_flat = np.array(axes_grid).flatten()
    lines     = {}
    colors    = [_color(i) for i in range(n)]

    for i, key in enumerate(metric_keys):
        ax = axes_flat[i]
        ax.set_facecolor("#1a1d27")
        ax.set_title(key, color="white", fontsize=9)
        ax.tick_params(colors="gray", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        ax.grid(True, color="#2a2d3a", linewidth=0.5)
        lines[key], = ax.plot([], [], color=colors[i], lw=1.2)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    plt.ion()
    plt.show(block=False)
    return fig, axes_grid, lines


def update_dashboard(fig, axes, lines, history: dict, step: int):
    xs = np.arange(max(0, step - PLOT_WINDOW), step)
    for key, line in lines.items():
        ydata = [v for v in list(history[key])[-PLOT_WINDOW:] if v is not None]
        if not ydata:
            continue
        line.set_xdata(xs[-len(ydata):])
        line.set_ydata(ydata)
        line.axes.relim()
        line.axes.autoscale_view()
    fig.canvas.draw_idle()
    fig.canvas.flush_events()


# ─────────────────────────────────────────────────────────────────────────────
# Per-episode saved plot
# ─────────────────────────────────────────────────────────────────────────────
def save_episode_dashboard(plot_dir, full_history: dict[str, list],
                           episode: int, total_reward: float, env_id: str):
    os.makedirs(plot_dir, exist_ok=True)
    keys  = list(full_history.keys())
    n     = len(keys)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    xs    = np.arange(len(next(iter(full_history.values()))))

    fig = plt.figure(figsize=(16, max(4, 3 * nrows)))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=0.55, wspace=0.35)

    for i, key in enumerate(keys):
        r, c = divmod(i, ncols)
        ax   = fig.add_subplot(gs[r, c])
        _style_ax(ax, key)
        ax.plot(xs, full_history[key], color=_color(i), lw=1.0)

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        fig.add_subplot(gs[r, c]).set_visible(False)

    fig.suptitle(
        f"{env_id}  |  Episode {episode}  |  {len(xs)} steps  |  reward {total_reward:.1f}",
        color="white", fontsize=11, y=0.98,
    )
    out = os.path.join(plot_dir, f"episode_{episode:03d}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    → saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate summary
# ─────────────────────────────────────────────────────────────────────────────
def build_aggregate(episode_histories: list[dict[str, list]]):
    """Collapse per-episode full_history into per-metric episode-mean arrays."""
    keys = list(episode_histories[0].keys())
    agg  = {}
    for key in keys:
        agg[key] = [float(np.mean(np.abs(ep[key]))) for ep in episode_histories]
    return agg   # agg[key] = list of length n_episodes


def print_aggregate_summary(agg: dict, n_episodes: int):
    sep = "─" * 72
    print(f"\n{sep}\n  EVALUATION SUMMARY  ({n_episodes} episodes)\n{sep}")
    for key, vals in agg.items():
        arr = np.array(vals)
        print(f"  {key:<32}  mean={arr.mean():.3f}  std={arr.std():.3f}"
              f"  min={arr.min():.3f}  max={arr.max():.3f}")
    print(sep + "\n")


def save_aggregate_dashboard(plot_dir: str, agg: dict, env_id: str):
    os.makedirs(plot_dir, exist_ok=True)
    keys     = list(agg.keys())
    n        = len(keys)
    ncols    = 3
    nrows    = (n + ncols - 1) // ncols
    episodes = np.arange(1, len(next(iter(agg.values()))) + 1)

    fig = plt.figure(figsize=(16, max(4, 3 * nrows)))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=0.55, wspace=0.35)

    for i, key in enumerate(keys):
        r, c  = divmod(i, ncols)
        ax    = fig.add_subplot(gs[r, c])
        color = _color(i)
        _style_ax(ax, key)
        ax.set_xlabel("episode", color="gray", fontsize=7)

        vals = np.array(agg[key])
        ax.plot(episodes, vals, color=color, lw=1.4, marker="o", markersize=3)
        mean_v, std_v = vals.mean(), vals.std()
        ax.axhline(mean_v, color=color, lw=0.8, ls="--", alpha=0.7,
                   label=f"μ={mean_v:.2f}")
        ax.fill_between(episodes, mean_v - std_v, mean_v + std_v,
                        color=color, alpha=0.12)
        ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white")

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        fig.add_subplot(gs[r, c]).set_visible(False)

    fig.suptitle(f"{env_id} — Aggregate ({len(episodes)} episodes)",
                 color="white", fontsize=12, y=0.98)
    out = os.path.join(plot_dir, "aggregate_summary.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  → aggregate saved to {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Camera helper
# ─────────────────────────────────────────────────────────────────────────────
def set_tracking_camera(env):
    try:
        viewer = env.unwrapped.mujoco_renderer.viewer
        if viewer is not None:
            viewer.cam.lookat[:] = env.unwrapped.data.qpos[:3]
    except AttributeError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Run — just the loop
# ─────────────────────────────────────────────────────────────────────────────
def run(config):
    frame_duration = 1.0 / config["fps"]
    env_id         = config["env"]
    n_episodes     = config["visualization_episodes"]
    plot_dir       = os.path.join(config["log_dir"], "eval_plots")

    print(f"Loading model: {config['visualization_model_path']}")
    model = SAC.load(config["visualization_model_path"])
    env   = DummyVecEnv([lambda: gym.make(env_id, render_mode="human")])
    if config['normalize']:
        env   = VecNormalize.load(os.path.join(config['log_dir'], 'vecnormalize.pkl'), env)
        env.training = False
        env.norm_reward = False
    extract  = get_extractor(env_id)          # ← pick extractor by env name

    # probe keys from one dummy step
    obs = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    env.step(action)
    keys = list(extract(env, action, 0.0).keys())

    fig, axes, lines  = make_dashboard(env_id, keys)
    history           = {k: deque(maxlen=PLOT_WINDOW) for k in keys}
    episode_histories = []

    for ep in range(n_episodes):
        obs          = env.reset()
        total_reward = 0.0
        step         = 0
        full_history = {k: [] for k in keys}
        for buf in history.values():
            buf.clear()

        while True:
            t0 = time.perf_counter()

            action, _  = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            total_reward += reward[0]
            step         += 1

            m = extract(env, action, total_reward)   # ← use selected extractor
            for k in keys:
                history[k].append(m[k])
                full_history[k].append(m[k])

            if step % PLOT_EVERY == 0:
                update_dashboard(fig, axes, lines, history, step)

            set_tracking_camera(env)

            sleep_for = frame_duration - (time.perf_counter() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)

            if done:
                break

        print(f"  Episode {ep + 1}: {step} steps | reward = {total_reward:.1f}")
        save_episode_dashboard(plot_dir, full_history, ep + 1, total_reward, env_id)
        episode_histories.append(full_history)

    env.close()

    agg = build_aggregate(episode_histories)
    print_aggregate_summary(agg, n_episodes)
    save_aggregate_dashboard(plot_dir, agg, env_id)

    print("Close the plot window to exit.")
    plt.ioff()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def handle_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    with open(parser.parse_args().config) as f:
        return yaml.safe_load(f)

def main():
    run(handle_args())

if __name__ == "__main__":
    main()
