"""
Visualize a trained SAC InvertedDoublePendulum-v5 model with live performance plots.

A second window shows live-updating plots:
  - Episode reward
  - Pole angular velocities (pole 1 & pole 2)
  - Cart velocity
  - Action magnitude
  - Cart position
  - Pole angles (pole 1 & pole 2)

After all episodes, an aggregated evaluation summary is printed and saved.

Requirements:
    pip install stable-baselines3[extra] gymnasium[mujoco] matplotlib

Usage:
    python visualize_pendulum.py
    python visualize_pendulum.py --model logs/inverted_double_pendulum_sac_model --fps 30 --episodes 5
"""

import os
import sys
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import deque
import gymnasium as gym
from stable_baselines3 import SAC

# ── Path setup ────────────────────────────────────────────────────────────────
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL    = "./logs/inverted_double_pendulum_sac_model"
DEFAULT_FPS      = 30
DEFAULT_EPISODES = 5
ENV_ID           = "InvertedDoublePendulum-v5"
PLOT_WINDOW      = 500
PLOT_DIR         = "./logs/eval_plots"


# ─────────────────────────────────────────────────────────────────────────────
# Metrics extraction
# InvertedDoublePendulum-v5 qpos: [cart_x, sin1, sin2, cos1, cos2]
# qvel: [cart_vel, pole1_ang_vel, pole2_ang_vel]
# ─────────────────────────────────────────────────────────────────────────────
def extract_metrics(env, action, cumulative_reward):
    d    = env.unwrapped.data
    qpos = d.qpos   # [cart_x, sin(θ1), sin(θ2), cos(θ1), cos(θ2)]
    qvel = d.qvel   # [cart_vel, θ1_dot, θ2_dot]

    cart_pos      = float(qpos[0])
    cart_vel      = float(qvel[0])
    pole1_ang_vel = float(qvel[1])
    pole2_ang_vel = float(qvel[2])

    # Recover angles from sin/cos
    pole1_angle = float(np.arctan2(qpos[1], qpos[3]) * 180 / np.pi)
    pole2_angle = float(np.arctan2(qpos[2], qpos[4]) * 180 / np.pi)

    action_mag = float(np.mean(np.abs(action)))

    return {
        "reward":        cumulative_reward,
        "cart_pos":      cart_pos,
        "cart_vel":      cart_vel,
        "pole1_ang_vel": pole1_ang_vel,
        "pole2_ang_vel": pole2_ang_vel,
        "pole1_angle":   pole1_angle,
        "pole2_angle":   pole2_angle,
        "action_mag":    action_mag,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Live dashboard
# ─────────────────────────────────────────────────────────────────────────────
def make_dashboard():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    ax_cfg = [
        # (row, col, title, ylabel, color)
        (0, 0, "Cumulative Reward",        "reward",    "#4fc3f7"),
        (0, 1, "Pole Angular Velocities",  "rad/s",     "#81c784"),
        (0, 2, "Cart Velocity",            "m/s",       "#ffb74d"),
        (1, 0, "Cart Position",            "m",         "#ce93d8"),
        (1, 1, "Action Magnitude",         "mean |a|",  "#f48fb1"),
        (1, 2, "Pole Angles",              "degrees",   "#80cbc4"),
        (2, 0, "Pole 1 Angle",             "degrees",   "#a5d6a7"),
        (2, 1, "Pole 2 Angle",             "degrees",   "#ef9a9a"),
        (2, 2, "Pole 1 vs Pole 2 Ang Vel", "rad/s",     "#ffe082"),
    ]

    axes, lines = {}, {}
    style = {"facecolor": "#1a1d27", "labelcolor": "white"}

    for row, col, title, ylabel, color in ax_cfg:
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor(style["facecolor"])
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.set_ylabel(ylabel, color=style["labelcolor"], fontsize=8)
        ax.tick_params(colors="gray", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        ax.grid(True, color="#2a2d3a", linewidth=0.5)
        axes[title] = ax

        if title == "Pole Angular Velocities":
            lines[title + "_p1"], = ax.plot([], [], color="#81c784", lw=1.2, label="pole 1")
            lines[title + "_p2"], = ax.plot([], [], color="#ff8a65", lw=1.2, label="pole 2")
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white", loc="upper right")
        elif title == "Pole Angles":
            lines[title + "_p1"], = ax.plot([], [], color="#80cbc4", lw=1.2, label="pole 1")
            lines[title + "_p2"], = ax.plot([], [], color="#ff8a65", lw=1.2, label="pole 2")
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white", loc="upper right")
        elif title == "Pole 1 vs Pole 2 Ang Vel":
            lines[title + "_p1"], = ax.plot([], [], color="#ffe082", lw=1.2, label="pole 1")
            lines[title + "_p2"], = ax.plot([], [], color="#ce93d8", lw=1.2, label="pole 2")
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white", loc="upper right")
        else:
            lines[title], = ax.plot([], [], color=color, lw=1.2)

    fig.suptitle("InvertedDoublePendulum-v5 Live Dashboard", color="white", fontsize=13, y=0.98)
    plt.ion()
    plt.show(block=False)
    return fig, axes, lines


def update_dashboard(fig, axes, lines, history, step):
    xs = np.arange(max(0, step - PLOT_WINDOW), step)

    def tail(key):
        return list(history[key])[-PLOT_WINDOW:]

    def set_data(line_key, ydata):
        lines[line_key].set_xdata(xs[-len(ydata):])
        lines[line_key].set_ydata(ydata)

    def autoscale(ax_key):
        axes[ax_key].relim()
        axes[ax_key].autoscale_view()

    # Single-line plots
    for title, hist_key in [
        ("Cumulative Reward", "reward"),
        ("Cart Velocity",     "cart_vel"),
        ("Cart Position",     "cart_pos"),
        ("Action Magnitude",  "action_mag"),
        ("Pole 1 Angle",      "pole1_angle"),
        ("Pole 2 Angle",      "pole2_angle"),
    ]:
        set_data(title, tail(hist_key))
        autoscale(title)

    # Dual-line plots
    set_data("Pole Angular Velocities_p1", tail("pole1_ang_vel"))
    set_data("Pole Angular Velocities_p2", tail("pole2_ang_vel"))
    autoscale("Pole Angular Velocities")

    set_data("Pole Angles_p1", tail("pole1_angle"))
    set_data("Pole Angles_p2", tail("pole2_angle"))
    autoscale("Pole Angles")

    set_data("Pole 1 vs Pole 2 Ang Vel_p1", tail("pole1_ang_vel"))
    set_data("Pole 1 vs Pole 2 Ang Vel_p2", tail("pole2_ang_vel"))
    autoscale("Pole 1 vs Pole 2 Ang Vel")

    fig.canvas.draw_idle()
    fig.canvas.flush_events()


# ─────────────────────────────────────────────────────────────────────────────
# Save per-episode dashboard snapshot
# ─────────────────────────────────────────────────────────────────────────────
def save_dashboard(full_history, episode, total_reward, n_steps):
    os.makedirs(PLOT_DIR, exist_ok=True)
    xs = np.arange(n_steps)

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    panels = [
        (0, 0, "Cumulative Reward",        "#4fc3f7", "reward",    [("reward",        None)]),
        (0, 1, "Pole Angular Velocities",  "#81c784", "rad/s",     [("pole1_ang_vel", "pole 1"), ("pole2_ang_vel", "pole 2")]),
        (0, 2, "Cart Velocity",            "#ffb74d", "m/s",       [("cart_vel",      None)]),
        (1, 0, "Cart Position",            "#ce93d8", "m",         [("cart_pos",      None)]),
        (1, 1, "Action Magnitude",         "#f48fb1", "mean |a|",  [("action_mag",    None)]),
        (1, 2, "Pole Angles",              "#80cbc4", "degrees",   [("pole1_angle",   "pole 1"), ("pole2_angle", "pole 2")]),
        (2, 0, "Pole 1 Angle",             "#a5d6a7", "degrees",   [("pole1_angle",   None)]),
        (2, 1, "Pole 2 Angle",             "#ef9a9a", "degrees",   [("pole2_angle",   None)]),
        (2, 2, "Pole 1 vs 2 Ang Vel",      "#ffe082", "rad/s",     [("pole1_ang_vel", "pole 1"), ("pole2_ang_vel", "pole 2")]),
    ]
    colors2 = {"pole 2": "#ff8a65"}

    for row, col, title, color, ylabel, series in panels:
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor("#1a1d27")
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.set_ylabel(ylabel, color="white", fontsize=8)
        ax.tick_params(colors="gray", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        ax.grid(True, color="#2a2d3a", linewidth=0.5)

        for hist_key, label in series:
            c = colors2.get(label, color)
            ax.plot(xs, full_history[hist_key], color=c, lw=1.0, label=label)
        if len(series) > 1:
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white", loc="upper right")

    fig.suptitle(
        f"InvertedDoublePendulum-v5  Episode {episode}  |  {n_steps} steps  |  reward {total_reward:.1f}",
        color="white", fontsize=12, y=0.98,
    )
    out = os.path.join(PLOT_DIR, f"episode_{episode:03d}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    → plot saved to {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate summary
# ─────────────────────────────────────────────────────────────────────────────
def print_aggregate_summary(agg):
    def row(label, arr, fmt=".2f"):
        arr = np.array(arr)
        return (f"  {label:<32}  "
                f"mean={arr.mean():{fmt}}  "
                f"std={arr.std():{fmt}}  "
                f"min={arr.min():{fmt}}  "
                f"max={arr.max():{fmt}}")

    sep = "─" * 76
    n   = len(agg["total_reward"])
    print(f"\n{sep}")
    print(f"  EVALUATION SUMMARY  ({n} episodes)  —  {ENV_ID}")
    print(sep)
    print(row("Total Reward",              agg["total_reward"],        ".1f"))
    print(row("Episode Length (steps)",    agg["episode_length"],      ".1f"))
    print(sep)
    print(row("Mean Cart Position",        agg["mean_cart_pos"]))
    print(row("Mean |Cart Velocity|",      agg["mean_cart_vel"]))
    print(row("Mean Action Magnitude",     agg["mean_action_mag"]))
    print(sep)
    print(row("Mean |Pole 1 Angle| (deg)", agg["mean_abs_pole1_angle"]))
    print(row("Mean |Pole 2 Angle| (deg)", agg["mean_abs_pole2_angle"]))
    print(row("Mean |Pole 1 Ang Vel|",     agg["mean_abs_pole1_ang_vel"]))
    print(row("Mean |Pole 2 Ang Vel|",     agg["mean_abs_pole2_ang_vel"]))
    print(sep)

    lengths      = np.array(agg["episode_length"])
    max_possible = lengths.max()
    early_term   = np.sum(lengths < max_possible)
    print(f"  Early terminations: {early_term}/{n} ({100*early_term/n:.1f}%)")
    print(sep + "\n")


def save_aggregate_dashboard(agg):
    os.makedirs(PLOT_DIR, exist_ok=True)
    episodes = np.arange(1, len(agg["total_reward"]) + 1)

    panels = [
        ("Total Reward",              "total_reward",           "#4fc3f7", "reward"),
        ("Episode Length",            "episode_length",         "#ce93d8", "steps"),
        ("Mean Cart Position",        "mean_cart_pos",          "#ffb74d", "m"),
        ("Mean |Cart Velocity|",      "mean_cart_vel",          "#81c784", "m/s"),
        ("Mean Action Magnitude",     "mean_action_mag",        "#f48fb1", "mean |a|"),
        ("Mean |Pole 1 Angle|",       "mean_abs_pole1_angle",   "#a5d6a7", "degrees"),
        ("Mean |Pole 2 Angle|",       "mean_abs_pole2_angle",   "#ef9a9a", "degrees"),
        ("Mean |Pole 1 Ang Vel|",     "mean_abs_pole1_ang_vel", "#80cbc4", "rad/s"),
        ("Mean |Pole 2 Ang Vel|",     "mean_abs_pole2_ang_vel", "#ffe082", "rad/s"),
    ]

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    for idx, (title, key, color, ylabel) in enumerate(panels):
        row_, col_ = divmod(idx, 3)
        ax = fig.add_subplot(gs[row_, col_])
        ax.set_facecolor("#1a1d27")
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.set_ylabel(ylabel, color="white", fontsize=8)
        ax.set_xlabel("episode", color="gray", fontsize=7)
        ax.tick_params(colors="gray", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        ax.grid(True, color="#2a2d3a", linewidth=0.5)

        vals = np.array(agg[key])
        ax.plot(episodes, vals, color=color, lw=1.4, marker="o", markersize=3)
        mean_val = vals.mean()
        std_val  = vals.std()
        ax.axhline(mean_val, color=color, lw=1.0, ls="--", alpha=0.7,
                   label=f"mean={mean_val:.2f}")
        ax.fill_between(episodes, mean_val - std_val, mean_val + std_val,
                        color=color, alpha=0.12)
        ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white")

    fig.suptitle(
        f"InvertedDoublePendulum-v5 Aggregate Evaluation  ({len(episodes)} episodes)",
        color="white", fontsize=13, y=0.98,
    )
    out = os.path.join(PLOT_DIR, "aggregate_summary.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  → aggregate plot saved to {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def run(model_path, fps, n_episodes):
    frame_duration = 1.0 / fps

    print(f"Loading model from: {model_path}")
    model = SAC.load(model_path)
    env   = gym.make(ENV_ID, render_mode="human")

    fig, axes, lines = make_dashboard()

    keys = ["reward", "cart_pos", "cart_vel",
            "pole1_ang_vel", "pole2_ang_vel",
            "pole1_angle", "pole2_angle", "action_mag"]

    history      = {k: deque(maxlen=PLOT_WINDOW) for k in keys}
    full_history = {k: [] for k in keys}

    agg = {
        "total_reward":           [],
        "episode_length":         [],
        "mean_cart_pos":          [],
        "mean_cart_vel":          [],
        "mean_action_mag":        [],
        "mean_abs_pole1_angle":   [],
        "mean_abs_pole2_angle":   [],
        "mean_abs_pole1_ang_vel": [],
        "mean_abs_pole2_ang_vel": [],
    }

    PLOT_EVERY = 4
    print(f"Running {n_episodes} episode(s) at {fps} FPS\n")

    for ep in range(n_episodes):
        obs, _       = env.reset()
        total_reward = 0.0
        step         = 0

        for buf in history.values():
            buf.clear()
        for buf in full_history.values():
            buf.clear()

        while True:
            t0 = time.perf_counter()

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            step += 1

            m = extract_metrics(env, action, total_reward)
            for k in keys:
                history[k].append(m[k])
                full_history[k].append(m[k])

            if step % PLOT_EVERY == 0:
                update_dashboard(fig, axes, lines, history, step)

            elapsed   = time.perf_counter() - t0
            sleep_for = frame_duration - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

            if terminated or truncated:
                break

        print(f"  Episode {ep + 1}: {step} steps, total reward = {total_reward:.1f}")
        save_dashboard(full_history, episode=ep + 1, total_reward=total_reward, n_steps=step)

        agg["total_reward"].append(total_reward)
        agg["episode_length"].append(step)
        agg["mean_cart_pos"].append(np.mean(np.abs(full_history["cart_pos"])))
        agg["mean_cart_vel"].append(np.mean(np.abs(full_history["cart_vel"])))
        agg["mean_action_mag"].append(np.mean(full_history["action_mag"]))
        agg["mean_abs_pole1_angle"].append(np.mean(np.abs(full_history["pole1_angle"])))
        agg["mean_abs_pole2_angle"].append(np.mean(np.abs(full_history["pole2_angle"])))
        agg["mean_abs_pole1_ang_vel"].append(np.mean(np.abs(full_history["pole1_ang_vel"])))
        agg["mean_abs_pole2_ang_vel"].append(np.mean(np.abs(full_history["pole2_ang_vel"])))

    env.close()
    print_aggregate_summary(agg)
    save_aggregate_dashboard(agg)

    print("Close the plot window to exit.")
    plt.ioff()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Visualize a trained SAC InvertedDoublePendulum-v5 model.")
    parser.add_argument("--model",    default=DEFAULT_MODEL,    help="Path to saved model (no .zip)")
    parser.add_argument("--fps",      type=float, default=DEFAULT_FPS,      help="Playback FPS")
    parser.add_argument("--episodes", type=int,   default=DEFAULT_EPISODES, help="Number of episodes")
    args = parser.parse_args()
    run(model_path=args.model, fps=args.fps, n_episodes=args.episodes)


if __name__ == "__main__":
    main()