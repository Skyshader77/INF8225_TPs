"""
Visualize a trained SAC Pusher-v5 model with live performance plots.

A window shows 8 live-updating plots relevant to the Pusher task:
  - Cumulative episode reward
  - Distance: fingertip → object  (want → 0)
  - Distance: object → goal       (want → 0)
  - Reward components: dist reward & control cost
  - Action magnitude
  - Fingertip XY position
  - Object XY position
  - Goal XY position

Requirements:
    pip install stable-baselines3[extra] gymnasium[mujoco] matplotlib

Usage:
    python visualize_pusher.py
    python visualize_pusher.py --model logs/best_model --fps 30 --episodes 5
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
DEFAULT_EPISODES = 3
ENV_ID           = "Pusher-v5"
PLOT_WINDOW      = 300      # number of recent steps shown in rolling plots
PLOT_DIR         = "./logs/eval_plots"

# ── Pusher-v5 reward weights (match gymnasium defaults) ───────────────────────
# reward = -dist_reward_weight * dist_fingertip_to_obj
#          - dist_reward_weight * dist_obj_to_goal
#          - control_cost_weight * sum(action^2)
DIST_REWARD_WEIGHT   = 1.0
CONTROL_COST_WEIGHT  = 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Metrics extraction  — uses the MuJoCo data struct directly
# ─────────────────────────────────────────────────────────────────────────────
def extract_metrics(env, action, reward, cumulative_reward):
    """
    Pull task-relevant quantities from the MuJoCo data struct.

    Pusher-v5 observation layout (23-dim):
      [0:7]   joint angles (7 DoF arm)
      [7:14]  joint velocities
      [14:17] fingertip position (x, y, z)
      [17:20] object (cylinder) position
      [20:23] goal position
    """
    d    = env.unwrapped.data
    obs  = env.unwrapped._get_obs()     # pull fresh obs for position slices

    fingertip_pos = obs[14:17].copy()   # (x, y, z)
    object_pos    = obs[17:20].copy()
    goal_pos      = obs[20:23].copy()

    dist_tip_to_obj  = float(np.linalg.norm(fingertip_pos - object_pos))
    dist_obj_to_goal = float(np.linalg.norm(object_pos    - goal_pos))

    action_mag   = float(np.mean(np.abs(action)))
    ctrl_cost    = CONTROL_COST_WEIGHT * float(np.sum(np.square(action)))
    dist_reward  = -(DIST_REWARD_WEIGHT * dist_tip_to_obj
                     + DIST_REWARD_WEIGHT * dist_obj_to_goal)

    return {
        "cumulative_reward":  cumulative_reward,
        "dist_tip_to_obj":    dist_tip_to_obj,
        "dist_obj_to_goal":   dist_obj_to_goal,
        "dist_reward":        dist_reward,
        "ctrl_cost":          ctrl_cost,
        "action_mag":         action_mag,
        # XY projections for position traces
        "fingertip_x":        float(fingertip_pos[0]),
        "fingertip_y":        float(fingertip_pos[1]),
        "object_x":           float(object_pos[0]),
        "object_y":           float(object_pos[1]),
        "goal_x":             float(goal_pos[0]),
        "goal_y":             float(goal_pos[1]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Live plot setup
# ─────────────────────────────────────────────────────────────────────────────
def make_dashboard():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    dark_bg  = "#1a1d27"
    dark_grid = "#2a2d3a"

    def style_ax(ax, title, ylabel):
        ax.set_facecolor(dark_bg)
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.set_ylabel(ylabel, color="white", fontsize=8)
        ax.tick_params(colors="gray", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        ax.grid(True, color=dark_grid, linewidth=0.5)

    axes, lines = {}, {}

    # (0,0) Cumulative reward
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, "Cumulative Reward", "reward")
    lines["cum_reward"], = ax.plot([], [], color="#4fc3f7", lw=1.4)
    axes["cum_reward"] = ax

    # (0,1) Fingertip → Object distance
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, "Fingertip → Object Distance", "metres")
    lines["dist_tip_to_obj"], = ax.plot([], [], color="#81c784", lw=1.2)
    axes["dist_tip_to_obj"] = ax

    # (0,2) Object → Goal distance
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, "Object → Goal Distance", "metres")
    lines["dist_obj_to_goal"], = ax.plot([], [], color="#ffb74d", lw=1.2)
    axes["dist_obj_to_goal"] = ax

    # (1,0) Reward decomposition
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, "Reward Components", "value")
    lines["dist_reward"], = ax.plot([], [], color="#a5d6a7", lw=1.2, label="dist reward")
    lines["ctrl_cost"],   = ax.plot([], [], color="#ef9a9a", lw=1.2, label="ctrl cost")
    ax.legend(fontsize=7, facecolor=dark_bg, labelcolor="white", loc="lower right")
    axes["reward_components"] = ax

    # (1,1) Action magnitude
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, "Action Magnitude", "mean |a|")
    lines["action_mag"], = ax.plot([], [], color="#f48fb1", lw=1.2)
    axes["action_mag"] = ax

    # (1,2) XY trace: fingertip (scatter-style — append single points)
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax, "Fingertip XY Trace", "y (m)")
    ax.set_xlabel("x (m)", color="white", fontsize=8)
    lines["fingertip_xy"], = ax.plot([], [], color="#80cbc4", lw=0.8, alpha=0.7)
    lines["fingertip_now"] = ax.scatter([], [], color="#80cbc4", s=30, zorder=5)
    axes["fingertip_xy"] = ax

    # (2,0) XY trace: object
    ax = fig.add_subplot(gs[2, 0])
    style_ax(ax, "Object XY Trace", "y (m)")
    ax.set_xlabel("x (m)", color="white", fontsize=8)
    lines["object_xy"],  = ax.plot([], [], color="#ce93d8", lw=0.8, alpha=0.7)
    lines["object_now"]  = ax.scatter([], [], color="#ce93d8", s=40, zorder=5)
    axes["object_xy"] = ax

    # (2,1) XY trace: goal (static dot + object overlay)
    ax = fig.add_subplot(gs[2, 1])
    style_ax(ax, "Object vs Goal (XY)", "y (m)")
    ax.set_xlabel("x (m)", color="white", fontsize=8)
    lines["goal_now"]       = ax.scatter([], [], color="#ffe082", s=80, marker="*",
                                         zorder=6, label="goal")
    lines["obj_vs_goal"],   = ax.plot([], [], color="#ce93d8", lw=0.8, alpha=0.6,
                                      label="object")
    lines["obj_vs_goal_now"]= ax.scatter([], [], color="#ce93d8", s=40, zorder=5)
    ax.legend(fontsize=7, facecolor=dark_bg, labelcolor="white", loc="upper right")
    axes["obj_vs_goal"] = ax

    # (2,2) Episode summary text panel
    ax = fig.add_subplot(gs[2, 2])
    ax.set_facecolor(dark_bg)
    ax.set_title("Episode Info", color="white", fontsize=9, pad=4)
    ax.axis("off")
    lines["info_text"] = ax.text(
        0.05, 0.95, "", transform=ax.transAxes,
        color="white", fontsize=9, va="top", family="monospace"
    )
    axes["info"] = ax

    fig.suptitle("Pusher-v5 Live Performance Dashboard",
                 color="white", fontsize=13, y=0.98)
    plt.ion()
    plt.show(block=False)
    return fig, axes, lines


def _tail(history, key):
    return list(history[key])[-PLOT_WINDOW:]


def update_dashboard(fig, axes, lines, history, step, ep_num):
    xs = np.arange(max(0, step - PLOT_WINDOW), step)

    def set_xy(line, ydata):
        lines[line].set_xdata(xs[-len(ydata):])
        lines[line].set_ydata(ydata)

    def autoscale(ax):
        ax.relim()
        ax.autoscale_view()

    # Time-series plots
    for line_key, hist_key, ax_key in [
        ("cum_reward",      "cumulative_reward", "cum_reward"),
        ("dist_tip_to_obj", "dist_tip_to_obj",   "dist_tip_to_obj"),
        ("dist_obj_to_goal","dist_obj_to_goal",  "dist_obj_to_goal"),
        ("dist_reward",     "dist_reward",        "reward_components"),
        ("ctrl_cost",       "ctrl_cost",           "reward_components"),
        ("action_mag",      "action_mag",          "action_mag"),
    ]:
        set_xy(line_key, _tail(history, hist_key))
    for ax_key in ["cum_reward", "dist_tip_to_obj", "dist_obj_to_goal",
                   "reward_components", "action_mag"]:
        autoscale(axes[ax_key])

    # XY traces (x vs y, not vs time)
    tip_x = _tail(history, "fingertip_x")
    tip_y = _tail(history, "fingertip_y")
    if tip_x:
        lines["fingertip_xy"].set_xdata(tip_x)
        lines["fingertip_xy"].set_ydata(tip_y)
        lines["fingertip_now"].set_offsets([[tip_x[-1], tip_y[-1]]])
        autoscale(axes["fingertip_xy"])

    obj_x = _tail(history, "object_x")
    obj_y = _tail(history, "object_y")
    if obj_x:
        lines["object_xy"].set_xdata(obj_x)
        lines["object_xy"].set_ydata(obj_y)
        lines["object_now"].set_offsets([[obj_x[-1], obj_y[-1]]])
        autoscale(axes["object_xy"])

    gx = list(history["goal_x"])[-1] if history["goal_x"] else 0
    gy = list(history["goal_y"])[-1] if history["goal_y"] else 0
    lines["goal_now"].set_offsets([[gx, gy]])
    lines["obj_vs_goal"].set_xdata(obj_x)
    lines["obj_vs_goal"].set_ydata(obj_y)
    if obj_x:
        lines["obj_vs_goal_now"].set_offsets([[obj_x[-1], obj_y[-1]]])
    autoscale(axes["obj_vs_goal"])

    # Info text
    d2g = list(history["dist_obj_to_goal"])[-1] if history["dist_obj_to_goal"] else 0
    d2t = list(history["dist_tip_to_obj"])[-1]  if history["dist_tip_to_obj"]  else 0
    cum = list(history["cumulative_reward"])[-1] if history["cumulative_reward"] else 0
    lines["info_text"].set_text(
        f"Episode : {ep_num}\n"
        f"Step    : {step}\n"
        f"\n"
        f"Cum rew : {cum:+.2f}\n"
        f"Tip→Obj : {d2t:.4f} m\n"
        f"Obj→Goal: {d2g:.4f} m\n"
    )

    fig.canvas.draw_idle()
    fig.canvas.flush_events()


# ─────────────────────────────────────────────────────────────────────────────
# Save static dashboard snapshot at episode end
# ─────────────────────────────────────────────────────────────────────────────
def save_dashboard(full_history, episode, total_reward, n_steps):
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    dark_bg   = "#1a1d27"
    dark_grid = "#2a2d3a"

    def styled(ax, title, ylabel):
        ax.set_facecolor(dark_bg)
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.set_ylabel(ylabel, color="white", fontsize=8)
        ax.tick_params(colors="gray", labelsize=7)
        for s in ax.spines.values():
            s.set_edgecolor("#333")
        ax.grid(True, color=dark_grid, linewidth=0.5)

    xs = np.arange(n_steps)
    fh = full_history   # shorthand

    plots = [
        (gs[0,0], "Cumulative Reward",           "reward",   [("#4fc3f7","cumulative_reward",None)]),
        (gs[0,1], "Fingertip → Object Distance", "metres",   [("#81c784","dist_tip_to_obj",None)]),
        (gs[0,2], "Object → Goal Distance",      "metres",   [("#ffb74d","dist_obj_to_goal",None)]),
        (gs[1,0], "Reward Components",            "value",   [("#a5d6a7","dist_reward","dist rew"),
                                                               ("#ef9a9a","ctrl_cost","ctrl cost")]),
        (gs[1,1], "Action Magnitude",             "mean |a|",[("#f48fb1","action_mag",None)]),
    ]

    for spec, title, ylabel, series in plots:
        ax = fig.add_subplot(spec)
        styled(ax, title, ylabel)
        for color, key, label in series:
            ax.plot(xs, fh[key], color=color, lw=1.0, label=label)
        if any(s[2] for s in series):
            ax.legend(fontsize=7, facecolor=dark_bg, labelcolor="white", loc="lower right")

    # Fingertip XY trace
    ax = fig.add_subplot(gs[1,2])
    styled(ax, "Fingertip XY Trace", "y (m)")
    ax.set_xlabel("x (m)", color="white", fontsize=8)
    ax.plot(fh["fingertip_x"], fh["fingertip_y"], color="#80cbc4", lw=0.8, alpha=0.7)
    ax.scatter([fh["fingertip_x"][-1]], [fh["fingertip_y"][-1]], color="#80cbc4", s=30, zorder=5)

    # Object XY trace
    ax = fig.add_subplot(gs[2,0])
    styled(ax, "Object XY Trace", "y (m)")
    ax.set_xlabel("x (m)", color="white", fontsize=8)
    ax.plot(fh["object_x"], fh["object_y"], color="#ce93d8", lw=0.8, alpha=0.7)
    ax.scatter([fh["object_x"][-1]], [fh["object_y"][-1]], color="#ce93d8", s=40, zorder=5)

    # Object vs Goal
    ax = fig.add_subplot(gs[2,1])
    styled(ax, "Object vs Goal (XY)", "y (m)")
    ax.set_xlabel("x (m)", color="white", fontsize=8)
    ax.plot(fh["object_x"], fh["object_y"], color="#ce93d8", lw=0.8, alpha=0.7, label="object")
    ax.scatter([fh["goal_x"][-1]], [fh["goal_y"][-1]], color="#ffe082", s=80,
               marker="*", zorder=6, label="goal")
    ax.legend(fontsize=7, facecolor=dark_bg, labelcolor="white", loc="upper right")

    # Summary text
    ax = fig.add_subplot(gs[2,2])
    ax.set_facecolor(dark_bg)
    ax.set_title("Episode Summary", color="white", fontsize=9, pad=4)
    ax.axis("off")
    final_d2g = fh["dist_obj_to_goal"][-1]
    final_d2t = fh["dist_tip_to_obj"][-1]
    ax.text(0.05, 0.95,
        f"Episode : {episode}\n"
        f"Steps   : {n_steps}\n"
        f"Total R : {total_reward:+.2f}\n"
        f"\n"
        f"Final tip→obj : {final_d2t:.4f} m\n"
        f"Final obj→goal: {final_d2g:.4f} m\n",
        transform=ax.transAxes, color="white",
        fontsize=10, va="top", family="monospace"
    )

    fig.suptitle(
        f"Pusher-v5  |  Episode {episode}  |  {n_steps} steps  |  reward {total_reward:.1f}",
        color="white", fontsize=12, y=0.98,
    )

    out = os.path.join(PLOT_DIR, f"episode_{episode:03d}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    → plot saved to {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def run(model_path, fps, n_episodes):
    frame_duration = 1.0 / fps

    print(f"Loading model from: {model_path}")
    model = SAC.load(model_path)
    env   = gym.make(ENV_ID, render_mode="human")

    fig, axes, lines = make_dashboard()

    keys = [
        "cumulative_reward", "dist_tip_to_obj", "dist_obj_to_goal",
        "dist_reward", "ctrl_cost", "action_mag",
        "fingertip_x", "fingertip_y",
        "object_x",    "object_y",
        "goal_x",      "goal_y",
    ]
    history      = {k: deque(maxlen=PLOT_WINDOW) for k in keys}
    full_history = {k: [] for k in keys}

    print(f"Running {n_episodes} episode(s) at {fps} FPS\n")

    PLOT_EVERY = 4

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
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1

            m = extract_metrics(env, action, reward, total_reward)
            for k in keys:
                history[k].append(m[k])
                full_history[k].append(m[k])

            if step % PLOT_EVERY == 0:
                update_dashboard(fig, axes, lines, history, step, ep + 1)

            elapsed   = time.perf_counter() - t0
            sleep_for = frame_duration - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

            if terminated or truncated:
                break

        print(f"  Episode {ep + 1}: {step} steps  |  total reward = {total_reward:.1f}")
        save_dashboard(full_history, episode=ep + 1,
                       total_reward=total_reward, n_steps=step)

    env.close()
    print("\nDone. Close the plot window to exit.")
    plt.ioff()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Visualize a trained SAC Pusher-v5 model.")
    parser.add_argument("--model",    default=DEFAULT_MODEL)
    parser.add_argument("--fps",      type=float, default=DEFAULT_FPS)
    parser.add_argument("--episodes", type=int,   default=DEFAULT_EPISODES)
    args = parser.parse_args()
    run(model_path=args.model, fps=args.fps, n_episodes=args.episodes)


if __name__ == "__main__":
    main()