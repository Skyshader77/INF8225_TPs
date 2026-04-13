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

PLOT_WINDOW = 500
PLOT_EVERY  = 60

def extract_metrics(env, action, cumulative_reward):
    d    = env.unwrapped.data
    m    = env.unwrapped.model

    forward_vel = float(d.body("torso").cvel[3])
    ctrl_cost   = float(np.sum(np.square(action)))

    contact_cost = 0.0
    if d.cfrc_ext is not None and len(d.cfrc_ext) > 0:
        contact_cost = min(float(np.sum(np.square(d.cfrc_ext))), 1.0)

    return {
        "reward":       float(cumulative_reward),
        "forward_vel":  forward_vel,
        "ctrl_cost":    ctrl_cost,
        "contact_cost": contact_cost,
    }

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

def make_dashboard(env_id: str):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle(f"{env_id} — Live Dashboard", color="white", fontsize=12)

    panels = [
        (0, 0, "Cumulative Reward",  "#4fc3f7"),
        (0, 1, "Forward Velocity",   "#81c784"),
        (1, 0, "Control Cost",       "#ef9a9a"),
        (1, 1, "Contact Cost",       "#ffb74d"),
    ]
    lines = {}
    for r, c, title, color in panels:
        ax = axes[r, c]
        ax.set_facecolor("#1a1d27")
        ax.set_title(title, color="white", fontsize=9)
        ax.tick_params(colors="gray", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        ax.grid(True, color="#2a2d3a", linewidth=0.5)
        lines[title], = ax.plot([], [], color=color, lw=1.2)

    plt.tight_layout()
    plt.ion()
    plt.show(block=False)
    return fig, axes, lines


def update_dashboard(fig, axes, lines, history: dict, step: int):
    mapping = {
        "Cumulative Reward": "reward",
        "Forward Velocity":  "forward_vel",
        "Control Cost":      "ctrl_cost",
        "Contact Cost":      "contact_cost",
    }
    xs = np.arange(max(0, step - PLOT_WINDOW), step)
    for title, key in mapping.items():
        ydata = list(history[key])[-PLOT_WINDOW:]
        lines[title].set_xdata(xs[-len(ydata):])
        lines[title].set_ydata(ydata)
        lines[title].axes.relim()
        lines[title].axes.autoscale_view()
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
    env   = gym.make(env_id, render_mode="human")

    # probe metric keys from a single reset
    env.reset()

    fig, axes, lines  = make_dashboard(env_id)
    keys              = ["reward", "forward_vel", "ctrl_cost", "contact_cost"]
    history           = {k: deque(maxlen=PLOT_WINDOW) for k in keys}
    episode_histories = []

    for ep in range(n_episodes):
        obs, _       = env.reset()
        total_reward = 0.0
        step         = 0
        full_history = {k: [] for k in keys}
        for buf in history.values():
            buf.clear()

        while True:
            t0 = time.perf_counter()

            action, _  = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            step         += 1

            m = extract_metrics(env, action, total_reward)
            for k in keys:
                history[k].append(m[k])
                full_history[k].append(m[k])

            if step % PLOT_EVERY == 0:
                update_dashboard(fig, axes, lines, history, step)

            set_tracking_camera(env)

            sleep_for = frame_duration - (time.perf_counter() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)

            if terminated or truncated:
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