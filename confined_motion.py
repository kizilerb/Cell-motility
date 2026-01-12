import numpy as np
import matplotlib.pyplot as plt

def generate_confined_motion(N, D, R_limit, dt=1.0):
    #dt      : Time interval between recorded frames

    # Wagner Logic: Discretize dt into 100 sub-steps to handle boundary collisions
    n_substeps = 100 
    dt_sub = dt / n_substeps
    sigma_sub = np.sqrt(2 * D * dt_sub)
    
    # Initialize trajectories starting at the center (0,0)
    x_obs = np.zeros(N)
    y_obs = np.zeros(N)
    
    # Tracking the "hidden" current position through sub-steps as Wagner proposed
    curr_x, curr_y = 0.0, 0.0
    
    for i in range(1, N):
        # Performing 100 mini-moves before the next "camera" frame
        for _ in range(n_substeps):
            # Generate a small Gaussian kick for the sub-step
            dx = np.random.normal(0, sigma_sub) # sigma_sub is used to get smaller distance for smaller (sub) step
            dy = np.random.normal(0, sigma_sub)
            
            trial_x = curr_x + dx
            trial_y = curr_y + dy
            
            # Wagner Boundary Condition: Update only if trial position is within radius
            # This is a rejection-based reflective boundary
            if np.sqrt(trial_x**2 + trial_y**2) < R_limit:
                curr_x, curr_y = trial_x, trial_y
            # Else: If it hits the wall, position remains the same for this sub-step
        
        # Record the final position after 100 sub-steps for the dataset
        x_obs[i] = curr_x
        y_obs[i] = curr_y
        
    return np.column_stack((x_obs, y_obs))

def calculate_msd(trajectory, time_step=1.0):
    # Calculate Mean Squared Displacement using the shifted array method.
    x = trajectory[:, 0]
    y = trajectory[:, 1]

    N = len(x)
    max_lag = N // 4

    msd_values = []
    lags_time = []

    for n in range(1, max_lag):
        diff_x = x[n:] - x[:-n]
        diff_y = y[n:] - y[:-n]

        squared_dist = diff_x**2 + diff_y**2
        msd = np.mean(squared_dist)

        msd_values.append(msd)
        lags_time.append(n * time_step)
        
    return np.array(lags_time), np.array(msd_values)

def visualize_analysis(track, title, theory_slope):
    # Plots Trajectory and Log-Log MSD with Normal and Plateau reference lines.

    lags, msd = calculate_msd(track)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # ----- Plot 1: Trajectory -------------------
    ax1.plot(track[:, 0], track[:, 1], alpha=0.7, lw=1)
    # Drawing the boundary circle with R radius
    circle = plt.Circle((0, 0), radius=np.max(np.sqrt(track[:,0]**2 + track[:,1]**2)), 
                         color='r', fill=False, linestyle='--', label='Boundary')
    ax1.add_patch(circle)
    ax1.scatter(track[0, 0], track[0, 1], c='green', label='Start')
    ax1.set_title(f"Trajectory: {title}")
    ax1.set_xlabel("X (μm)")
    ax1.set_ylabel("Y (μm)")
    ax1.axis('equal')
    ax1.legend()

    # ----- Plot 2: MSD (Log-Log) -------
    ax2.loglog(lags, msd, '.-', alpha=0.6, label='Data MSD')
    
    # Normal motion baseline (Slope = 1.0)
    brownian_line = msd[0] * (lags / lags[0])**1.0
    ax2.loglog(lags, brownian_line, color='grey', linestyle='--', alpha=0.5, label='Normal (Slope=1.0)')

    # Plateau Reference: In confined motion, MSD levels off
    fit_line = msd[0] * (lags / lags[0])**theory_slope
    ax2.loglog(lags, fit_line, 'r--', label=f'Plateau Ref (Slope->0)')
    
    ax2.set_title(f"MSD (Log-Log): {title}")
    ax2.set_xlabel("Time Lag (tau)")
    ax2.set_ylabel("MSD (μm²)")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    N_frames = 500
    D_val = np.random.uniform(0.05, 0.2)   # Diffusion coefficient (µm²/s)
    R_val = np.random.uniform(5.0, 15.0)   # Circular Boundary radius in µm

    """
    These values are used to get the graph line closer to the plateau
    D_val = 0.2
    R_val= 5.0
    N_frames = 2000
    """
    
    # Generate the confined track
    confined_track = generate_confined_motion(N_frames, D_val, R_val)
    
    # Visualize: theory_slope is set to ~0 to represent the plateau
    # Plateu : The physical limit where the cell can no longer move further away.
    visualize_analysis(confined_track, f"Confined Motion (D={D_val:.2f}, R={R_val:.1f}μm)", theory_slope=0.05)


if __name__ == "__main__":
    main()
   