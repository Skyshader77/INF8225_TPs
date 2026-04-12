"""
Visualize a trained SAC Ant-v5 model with live performance plots.
The camera tracks the ant so it never walks off screen.

A second window shows 8 live-updating plots:
  - Episode reward & length
  - Forward & lateral velocity
  - Torso height
  - Action magnitude
  - Reward components (forward reward, control cost, contact cost, health bonus)
  - Torso roll & pitch

After all episodes, an aggregated evaluation summary is printed and saved.

Requirements:
    pip install stable-baselines3[extra] gymnasium[mujoco] matplotlib

Usage:
    python visualize_ant.py
    python visualize_ant.py --model logs/best_model --fps 15 --episodes 5
"""

import os
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # interactive backend; try "Qt5Agg" if this fails
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import deque
import gymnasium as gym
from stable_baselines3 import SAC

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL    = "./logs/best_model"
DEFAULT_FPS      = 30
DEFAULT_EPISODES = 20
ENV_ID           = "Ant-v5"
PLOT_WINDOW      = 500      # number of recent steps shown in rolling plots
PLOT_DIR         = "./logs/eval_plots"

# ── Camera ────────────────────────────────────────────────────────────────────
CAM_DISTANCE  = 6.0
CAM_AZIMUTH   = 135
CAM_ELEVATION = -20

# ── Ant-v5 reward weights (match gymnasium defaults) ──────────────────────────
FORWARD_REWARD_WEIGHT  = 1.0
CTRL_COST_WEIGHT       = 0.5
CONTACT_COST_WEIGHT    = 5e-4
HEALTHY_REWARD         = 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────────────────────────────────────
def set_tracking_camera(env):
    mujoco_env = env.unwrapped
    torso_pos  = mujoco_env.data.qpos[:3].copy()
    cam = mujoco_env.mujoco_renderer.viewer.cam
    cam.lookat[0] = torso_pos[0]
    cam.lookat[1] = torso_pos[1]
    cam.lookat[2] = torso_pos[2]
    cam.distance  = CAM_DISTANCE
    cam.azimuth   = CAM_AZIMUTH
    cam.elevation = CAM_ELEVATION


# ─────────────────────────────────────────────────────────────────────────────
# Metrics extraction
# ─────────────────────────────────────────────────────────────────────────────
def extract_metrics(env, action, reward):
    """Pull physics quantities directly from the MuJoCo data struct."""
    d   = env.unwrapped.data
    qpos = d.qpos
    qvel = d.qvel

    forward_vel  = float(qvel[0])          # x velocity
    lateral_vel  = float(qvel[1])          # y velocity
    torso_height = float(qpos[2])          # z position of root

    # Torso orientation from quaternion (qpos[3:7])
    qw, qx, qy, qz = qpos[3], qpos[4], qpos[5], qpos[6]
    roll  = float(np.arctan2(2*(qw*qx + qy*qz), 1 - 2*(qx**2 + qy**2)) * 180/np.pi)
    pitch = float(np.arcsin(np.clip(2*(qw*qy - qz*qx), -1, 1)) * 180/np.pi)

    action_mag = float(np.mean(np.abs(action)))

    # Decompose reward components
    forward_reward = FORWARD_REWARD_WEIGHT  * forward_vel
    ctrl_cost      = CTRL_COST_WEIGHT       * float(np.sum(np.square(action)))
    # contact cost: sum of clipped external contact forces
    contact_forces = d.cfrc_ext            # shape (nbody, 6)
    contact_cost   = CONTACT_COST_WEIGHT   * float(np.sum(np.square(contact_forces)))
    contact_cost   = min(contact_cost, 1.0)  # gymnasium clips at 1.0
    healthy_reward = HEALTHY_REWARD

    return {
        "reward":         reward,
        "forward_vel":    forward_vel,
        "lateral_vel":    lateral_vel,
        "torso_height":   torso_height,
        "roll":           roll,
        "pitch":          pitch,
        "action_mag":     action_mag,
        "forward_reward": forward_reward,
        "ctrl_cost":      ctrl_cost,
        "contact_cost":   contact_cost,
        "healthy_reward": healthy_reward,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Live plot setup
# ─────────────────────────────────────────────────────────────────────────────
def make_dashboard():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    ax_cfg = [
        # (row, col, title, ylabel, color)
        (0, 0, "Cumulative Reward",       "reward",        "#4fc3f7"),
        (0, 1, "Forward Velocity (x)",    "m/s",           "#81c784"),
        (0, 2, "Lateral Drift (y)",       "m/s",           "#ffb74d"),
        (1, 0, "Torso Height",            "m",             "#ce93d8"),
        (1, 1, "Action Magnitude",        "mean |a|",      "#f48fb1"),
        (1, 2, "Torso Roll & Pitch",      "degrees",       "#80cbc4"),
        (2, 0, "Forward Reward",          "reward",        "#a5d6a7"),
        (2, 1, "Control + Contact Cost",  "cost",          "#ef9a9a"),
        (2, 2, "Healthy Bonus",           "reward",        "#ffe082"),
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
        key = title
        axes[key] = ax

        if key == "Torso Roll & Pitch":
            lines[key + "_roll"],  = ax.plot([], [], color="#80cbc4", lw=1.2, label="roll")
            lines[key + "_pitch"], = ax.plot([], [], color="#ff8a65", lw=1.2, label="pitch")
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white", loc="upper right")
        elif key == "Control + Contact Cost":
            lines[key + "_ctrl"],    = ax.plot([], [], color="#ef9a9a", lw=1.2, label="ctrl")
            lines[key + "_contact"], = ax.plot([], [], color="#ffcc02", lw=1.2, label="contact")
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white", loc="upper right")
        else:
            lines[key], = ax.plot([], [], color=color, lw=1.2)

    fig.suptitle("Ant-v5 Live Performance Dashboard", color="white", fontsize=13, y=0.98)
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

    # simple single-line plots
    mappings = {
        "Cumulative Reward":  ("reward",        "Cumulative Reward"),
        "Forward Velocity (x)": ("forward_vel", "Forward Velocity (x)"),
        "Lateral Drift (y)":  ("lateral_vel",   "Lateral Drift (y)"),
        "Torso Height":       ("torso_height",  "Torso Height"),
        "Action Magnitude":   ("action_mag",    "Action Magnitude"),
        "Forward Reward":     ("forward_reward","Forward Reward"),
        "Healthy Bonus":      ("healthy_reward","Healthy Bonus"),
    }
    for ax_key, (hist_key, line_key) in mappings.items():
        set_data(line_key, tail(hist_key))
        autoscale(ax_key)

    # dual-line: roll & pitch
    set_data("Torso Roll & Pitch_roll",  tail("roll"))
    set_data("Torso Roll & Pitch_pitch", tail("pitch"))
    autoscale("Torso Roll & Pitch")

    # dual-line: ctrl + contact cost
    set_data("Control + Contact Cost_ctrl",    tail("ctrl_cost"))
    set_data("Control + Contact Cost_contact", tail("contact_cost"))
    autoscale("Control + Contact Cost")

    fig.canvas.draw_idle()
    fig.canvas.flush_events()


# ─────────────────────────────────────────────────────────────────────────────
# Save dashboard snapshot for a full episode history (no rolling window limit)
# ─────────────────────────────────────────────────────────────────────────────
def save_dashboard(full_history: dict, episode: int, total_reward: float, n_steps: int):
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    ax_cfg = [
        (0, 0, "Cumulative Reward",      "reward",   "#4fc3f7", [("reward",         None)]),
        (0, 1, "Forward Velocity (x)",   "m/s",      "#81c784", [("forward_vel",     None)]),
        (0, 2, "Lateral Drift (y)",      "m/s",      "#ffb74d", [("lateral_vel",     None)]),
        (1, 0, "Torso Height",           "m",        "#ce93d8", [("torso_height",    None)]),
        (1, 1, "Action Magnitude",       "mean |a|", "#f48fb1", [("action_mag",      None)]),
        (1, 2, "Torso Roll & Pitch",     "degrees",  "#80cbc4", [("roll",  "roll"), ("pitch", "pitch")]),
        (2, 0, "Forward Reward",         "reward",   "#a5d6a7", [("forward_reward",  None)]),
        (2, 1, "Control + Contact Cost", "cost",     "#ef9a9a", [("ctrl_cost", "ctrl"), ("contact_cost", "contact")]),
        (2, 2, "Healthy Bonus",          "reward",   "#ffe082", [("healthy_reward",  None)]),
    ]
    colors2 = {"pitch": "#ff8a65", "contact": "#ffcc02"}

    xs = np.arange(n_steps)

    for row, col, title, ylabel, color, series in ax_cfg:
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor("#1a1d27")
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.set_ylabel(ylabel, color="white", fontsize=8)
        ax.tick_params(colors="gray", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        ax.grid(True, color="#2a2d3a", linewidth=0.5)

        for hist_key, label in series:
            c     = colors2.get(label, color)
            ydata = full_history[hist_key]
            ax.plot(xs, ydata, color=c, lw=1.0, label=label)

        if len(series) > 1:
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white", loc="upper right")

    fig.suptitle(
        f"Ant-v5 Episode {episode}  |  {n_steps} steps  |  reward {total_reward:.1f}",
        color="white", fontsize=12, y=0.98,
    )

    out = os.path.join(PLOT_DIR, f"episode_{episode:03d}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    → plot saved to {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate evaluation summary across all episodes
# ─────────────────────────────────────────────────────────────────────────────
def print_aggregate_summary(agg: dict):
    """Pretty-print a summary table to stdout."""
    rewards  = np.array(agg["total_reward"])
    lengths  = np.array(agg["episode_length"])
    fwd_vel  = np.array(agg["mean_forward_vel"])
    lat_vel  = np.array(agg["mean_lateral_vel"])
    heights  = np.array(agg["mean_torso_height"])
    act_mag  = np.array(agg["mean_action_mag"])
    fwd_rew  = np.array(agg["mean_forward_reward"])
    ctrl     = np.array(agg["mean_ctrl_cost"])
    contact  = np.array(agg["mean_contact_cost"])
    rolls    = np.array(agg["mean_abs_roll"])
    pitches  = np.array(agg["mean_abs_pitch"])

    def row(label, arr, fmt=".2f"):
        return (f"  {label:<28}  "
                f"mean={arr.mean():{fmt}}  "
                f"std={arr.std():{fmt}}  "
                f"min={arr.min():{fmt}}  "
                f"max={arr.max():{fmt}}")

    sep = "─" * 72
    print(f"\n{sep}")
    print(f"  EVALUATION SUMMARY  ({len(rewards)} episodes)")
    print(sep)
    print(row("Total Reward",         rewards,  ".1f"))
    print(row("Episode Length (steps)", lengths, ".1f"))
    print(sep)
    print(row("Mean Forward Velocity",  fwd_vel))
    print(row("Mean Lateral Drift",     lat_vel))
    print(row("Mean Torso Height",      heights))
    print(row("Mean Action Magnitude",  act_mag))
    print(sep)
    print(row("Mean Forward Reward",    fwd_rew))
    print(row("Mean Control Cost",      ctrl))
    print(row("Mean Contact Cost",      contact))
    print(sep)
    print(row("Mean |Roll|  (deg)",     rolls))
    print(row("Mean |Pitch| (deg)",     pitches))
    print(sep)

    # Early-termination rate
    max_possible = lengths.max()
    early_term   = np.sum(lengths < max_possible)
    print(f"  Early terminations: {early_term}/{len(lengths)} "
          f"({100*early_term/len(lengths):.1f}%)")
    print(sep + "\n")


def save_aggregate_dashboard(agg: dict):
    """
    9-panel figure where each panel shows the per-episode value of one metric,
    with a horizontal mean line and ±1 std band.
    """
    os.makedirs(PLOT_DIR, exist_ok=True)

    episodes = np.arange(1, len(agg["total_reward"]) + 1)

    panels = [
        ("Total Reward",          "total_reward",        "#4fc3f7", "reward"),
        ("Episode Length",        "episode_length",      "#ce93d8", "steps"),
        ("Mean Forward Velocity", "mean_forward_vel",    "#81c784", "m/s"),
        ("Mean Lateral Drift",    "mean_lateral_vel",    "#ffb74d", "m/s"),
        ("Mean Torso Height",     "mean_torso_height",   "#ce93d8", "m"),
        ("Mean Action Magnitude", "mean_action_mag",     "#f48fb1", "mean |a|"),
        ("Mean Forward Reward",   "mean_forward_reward", "#a5d6a7", "reward"),
        ("Mean Control Cost",     "mean_ctrl_cost",      "#ef9a9a", "cost"),
        ("Mean |Roll| & |Pitch|", None,                  "#80cbc4", "degrees"),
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

        if title == "Mean |Roll| & |Pitch|":
            for sub_key, sub_color, label in [
                ("mean_abs_roll",  "#80cbc4", "roll"),
                ("mean_abs_pitch", "#ff8a65", "pitch"),
            ]:
                vals = np.array(agg[sub_key])
                ax.plot(episodes, vals, color=sub_color, lw=1.4, marker="o",
                        markersize=3, label=label)
                ax.axhline(vals.mean(), color=sub_color, lw=0.8, ls="--", alpha=0.6)
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white")
        else:
            vals = np.array(agg[key])
            ax.plot(episodes, vals, color=color, lw=1.4, marker="o", markersize=3)

            mean_val = vals.mean()
            std_val  = vals.std()
            ax.axhline(mean_val, color=color, lw=1.0, ls="--", alpha=0.7,
                       label=f"mean={mean_val:.2f}")
            ax.fill_between(episodes,
                            mean_val - std_val,
                            mean_val + std_val,
                            color=color, alpha=0.12)
            ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white")

    fig.suptitle(
        f"Ant-v5 Aggregate Evaluation  ({len(episodes)} episodes)",
        color="white", fontsize=13, y=0.98,
    )

    out = os.path.join(PLOT_DIR, "aggregate_summary.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  → aggregate plot saved to {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def run(model_path: str, fps: float, n_episodes: int):
    frame_duration = 1.0 / fps

    print(f"Loading model from: {model_path}")
    model = SAC.load(model_path)
    env   = gym.make(ENV_ID, render_mode="human")

    fig, axes, lines = make_dashboard()

    # rolling history buffers (live display only)
    keys = ["reward", "forward_vel", "lateral_vel", "torso_height",
            "roll", "pitch", "action_mag",
            "forward_reward", "ctrl_cost", "contact_cost", "healthy_reward"]
    history      = {k: deque(maxlen=PLOT_WINDOW) for k in keys}
    full_history = {k: [] for k in keys}   # unbounded — used for saved plots

    # ── Per-episode aggregate collector ───────────────────────────────────────
    agg = {
        "total_reward":        [],
        "episode_length":      [],
        "mean_forward_vel":    [],
        "mean_lateral_vel":    [],
        "mean_torso_height":   [],
        "mean_action_mag":     [],
        "mean_forward_reward": [],
        "mean_ctrl_cost":      [],
        "mean_contact_cost":   [],
        "mean_abs_roll":       [],
        "mean_abs_pitch":      [],
    }

    print(f"Running {n_episodes} episode(s) at {fps} FPS\n")

    PLOT_EVERY = 4   # redraw dashboard every N steps (keeps rendering smooth)

    for ep in range(n_episodes):
        obs, _       = env.reset()
        total_reward = 0.0
        step         = 0

        # clear history between episodes so plots show current episode only
        for buf in history.values():
            buf.clear()
        for buf in full_history.values():
            buf.clear()

        while True:
            t0 = time.perf_counter()

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1

            # collect metrics
            m = extract_metrics(env, action, total_reward)
            for k in keys:
                history[k].append(m[k])
                full_history[k].append(m[k])

            # update live plots
            if step % PLOT_EVERY == 0:
                update_dashboard(fig, axes, lines, history, step)

            set_tracking_camera(env)

            elapsed    = time.perf_counter() - t0
            sleep_for  = frame_duration - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

            if terminated or truncated:
                break

        print(f"  Episode {ep + 1}: {step} steps, total reward = {total_reward:.1f}")
        save_dashboard(full_history, episode=ep + 1, total_reward=total_reward, n_steps=step)

        # ── Accumulate per-episode aggregate stats ─────────────────────────
        agg["total_reward"].append(total_reward)
        agg["episode_length"].append(step)
        agg["mean_forward_vel"].append(np.mean(full_history["forward_vel"]))
        agg["mean_lateral_vel"].append(np.mean(np.abs(full_history["lateral_vel"])))
        agg["mean_torso_height"].append(np.mean(full_history["torso_height"]))
        agg["mean_action_mag"].append(np.mean(full_history["action_mag"]))
        agg["mean_forward_reward"].append(np.mean(full_history["forward_reward"]))
        agg["mean_ctrl_cost"].append(np.mean(full_history["ctrl_cost"]))
        agg["mean_contact_cost"].append(np.mean(full_history["contact_cost"]))
        agg["mean_abs_roll"].append(np.mean(np.abs(full_history["roll"])))
        agg["mean_abs_pitch"].append(np.mean(np.abs(full_history["pitch"])))

    env.close()

    # ── Final aggregate report ─────────────────────────────────────────────
    print_aggregate_summary(agg)
    save_aggregate_dashboard(agg)

    print("Close the plot window to exit.")
    plt.ioff()
    plt.show()   # keep dashboard open after simulation ends


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Visualize a trained SAC Ant-v5 model.")
    parser.add_argument("--model",    default=DEFAULT_MODEL,    help="Path to saved model (no .zip)")
    parser.add_argument("--fps",      type=float, default=DEFAULT_FPS,      help="Playback FPS")
    parser.add_argument("--episodes", type=int,   default=DEFAULT_EPISODES, help="Number of episodes")
    args = parser.parse_args()
    run(model_path=args.model, fps=args.fps, n_episodes=args.episodes)


if __name__ == "__main__":
    main()
