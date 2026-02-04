import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
from environments.chip_env import ChipPlacementEnv
from stable_baselines3 import PPO

st.set_page_config(page_title="Silicon Layout Optimiser", layout="wide")
st.title("🏗️ Silicon Layout Optimiser")
st.markdown("""
    This dashboard visualizes a **PPO Reinforcement Learning agent** solving the Macro Placement problem.
    The goal is to minimize **HPWL (Half-Perimeter Wire Length)** while avoiding block overlaps.
""")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    
    st.subheader("Environment")
    grid_size = st.slider("Grid Size (N x N)", 5, 50, 10)
    num_blocks = st.slider("Number of Macros", 1, 50, 5)

    st.subheader("Simulation")
    speed = st.slider("Simulation Speed", 0.1, 1.0, 0.5)
    run_sim = st.button("Run Placement Inference")

# Initialize environment
env = ChipPlacementEnv(grid_size=grid_size, num_blocks=num_blocks)

# model = PPO.load("chip_placer")
model = PPO("MultiInputPolicy", env, verbose=0)

if run_sim:
    obs, info = env.reset()
    terminated = False
    step = 0

    # Layout cols
    col1, col2 = st.columns([2,1])
    grid_placeholder = col1.empty()
    metrics_placeholder = col2.empty()
    chart_placeholder = st.empty()

    hpwl_history = []

    while not terminated:
        # Agent predics best coordinate
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Calculate current HPWL for the chart
        current_hpwl = env._calculate_hpwl() if len(env.placed_coords) > 1 else 0
        hpwl_history.append(current_hpwl)
        
        # 1. Visualize the Chip Grid
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(obs['grid'], cmap='Blues', origin='lower')
        ax.set_title(f"Placing Macro {step + 1}")
        # Add coordinate labels
        for i, (px, py) in enumerate(env.placed_coords):
            ax.text(py, px, f"M{i}", ha='center', va='center', color='white', fontweight='bold')
        
        grid_placeholder.pyplot(fig)
        plt.close(fig)

        # 2. Metrics
        with metrics_placeholder.container():
            st.metric("Current HPWL", f"{current_hpwl:.2f}")
            st.metric("Step", f"{step + 1} / {num_blocks}")
            if reward < -5:
                st.error("Overlap Detected!")

        step += 1
        time.sleep(1 - speed)

    st.success("Placement Cycle Complete!")
    st.line_chart(hpwl_history)
