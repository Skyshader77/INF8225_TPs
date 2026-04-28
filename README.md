# Soft Actor-Critic Exploration Study

## Overview

This project investigates exploration strategies in continuous control using Soft Actor-Critic (SAC). The goal is to analyze how entropy-based reinforcement learning performs across environments of varying complexity, and how additional techniques such as normalization and Hindsight Experience Replay (HER) can improve performance in challenging scenarios.

We evaluate SAC on a range of simulated robotics tasks and study:

* The effectiveness of entropy-driven exploration
* The impact of observation normalization
* The benefits of HER in sparse reward settings

## Features

- SAC training and evaluation using the StableBaseline3 library
- Support for the MuJoCo environments
- Optional enhancements:
- Observation normalization
- Hindsight Experience Replay (HER)
- Logging and visualization of training performance

## Project Structure
```
.
├── src/                # Core implementation (SAC, training loop, utilities)
│   ├── General/        # Generic training and evaluation scripts with config files
│   ├── GraphPlotting/  # Graphing utility
│   └── Pusher/         # Environment specific to pusher, which requires HER
├── inf8225Project/     # Pixi environment
└── README.md
```

# Installation

## Requirements
- Python 3.x
- Pixi

## Setup

### Clone the repository

```
git clone git@github.com:Skyshader77/INF8225_Project.git
cd INF8225_Project
```

### Create environment

```
cd inf8225Project
pixi install
```

## How to Run

### Activate environment

```
cd inf8225Project
pixi s
```

### Training
```
cd src/General
python train.py --config cheetah_config.yaml
```

### Evaluation
```
cd src/General
python visualize.py --config cheetah_config.yaml
```

## Creators

This project was done in the context of the class INF8225 - I.A.:tech. probabilistes et d'apprentissage during the semester of H26.

- Alexandre Nguyen 1631518
- Thierry Champion 2250224
