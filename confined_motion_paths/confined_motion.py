import numpy as np
import matplotlib.pyplot as plt


def get_random_confined_params():
    """
    Returns randomized D (Diffusion Coefficient) and R (Boundary Radius).
    Ensures data diversity for the LSTM model.
    - D is interpreted as µm²/min (Typical slow diffusion in dense extracellular matrix)
    - R represents the confinement limit of the cell's center of mass (1 to 5 µm wiggle room)
    """
    D_val = np.random.uniform(0.1, 50.0) # Diffusion Coefficient for whole cells (µm²/hour)
    R_val = np.random.uniform(3.0, 10.0) # Confinement Radius suitable for a 10-20 µm cell (µm)
    return D_val, R_val


def generate_confined_motion(N, D, R_limit, dt=600.0):
    #dt      : Time interval between recorded frames
    D = D / 3600.0  # Convert µm²/h to µm²/s
    # Wagner Logic: Discretize dt into 100 sub-steps to handle boundary collisions
    n_substeps = 100 
    dt_sub = dt / n_substeps
    sigma_sub = np.sqrt(2 * D * dt_sub)
    
    # Initialize trajectories starting at the center (0,0)
    x_obs = np.zeros(N)
    y_obs = np.zeros(N)
    
    # Tracking the "hidden" current position through sub-steps as Wagner proposed
    curr_x, curr_y = 0.0, 0.0
    
    # Generate a small Gaussian kick for the sub-step
    # Generate ALL random noise for this specific cell in one single massive batch before the loop starts
    dx_matrix = np.random.normal(0, sigma_sub, (N, n_substeps)) # sigma_sub is used to get smaller distance for smaller (sub) step
    dy_matrix = np.random.normal(0, sigma_sub, (N, n_substeps))

    # We square the radius once here, so we don't have to calculate np.sqrt() 100 million times below
    R_squared = R_limit**2

    for i in range(1, N):
        # Performing 100 mini-moves before the next "camera" frame
        for j in range(n_substeps):

            # Pre-generated noise is added to the matrices.
            trial_x = curr_x + dx_matrix[i, j]
            trial_y = curr_y + dy_matrix[i, j]
            
            # Wagner Boundary Condition: Update only if trial position is within radius
            # This is a rejection-based reflective boundary
            if (trial_x**2 + trial_y**2) < R_squared:
                curr_x, curr_y = trial_x, trial_y
            # Else: If it hits the wall, position remains the same for this sub-step
        
        # Record the final position after 100 sub-steps for the dataset
        x_obs[i] = curr_x
        y_obs[i] = curr_y
    
    # Pick a random microscope tracking error scale (10nm to 100nm)
    noise_sigma = np.random.uniform(0.01, 0.1)

    # Generate and add random measurement noise directly to the physical positions
    noisy_x = x_obs + np.random.normal(0, noise_sigma, N)
    noisy_y = y_obs + np.random.normal(0, noise_sigma, N)

    noisy_x = np.insert(noisy_x, 0, 0.0)
    noisy_y = np.insert(noisy_y, 0, 0.0)

    return np.column_stack((noisy_x, noisy_y))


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

def visualize_analysis(track, title, theory_slope, dt=1.0):
    # Plots Trajectory and Log-Log MSD with Normal and Plateau reference lines.

    lags, msd = calculate_msd(track, time_step=dt)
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


def generate_multiple_trajectories_confined(num_samples, N_steps, dt):
    """
    Generates dataset for confined tracks.
    Randomizes parameters PER TRACK to ensure ML data diversity.
    """
    print(f"Generating {num_samples} confined trajectories...")
    all_trajectories = []
    
    for i in range(num_samples):
        D_val, R_val = get_random_confined_params()
        
        single_track = generate_confined_motion(N_steps, D_val, R_val, dt=dt)
        all_trajectories.append(single_track)
        print(f"Generating data number {i + 1}")
        
    final_dataset = np.array(all_trajectories)
    print(f"Successfully generated dataset with shape: {final_dataset.shape}")
    return final_dataset


def data_generation_to_be_saved(N_steps, dt, num_samples):
    print("\n--- PART 2: Generating dataset for LSTM ---")
    dataset_array = generate_multiple_trajectories_confined(num_samples, N_steps, dt)
    
    # Label for Confined Diffusion is 2! (np.full creates an array completely filled with 2s)
    labels = np.full(num_samples, 2) 
    
    # Save using X and y notation
    np.savez_compressed('../Data_Sets/confined_diffusion_dataset.npz', X=dataset_array, y=labels)
    print("Confined Motion Dataset (Label 2) saved and ready for LSTM!")


def main():

    N_frames = 144            # 24-hour observation window (Fixed sequence length)
    time_step = 10.0 * 60.0   # 10 minutes = 600 seconds (Temporal resolution)

    # Circular Boundary radius in µm
    # Diffusion coefficient (µm²/s)
    D_val, R_val = get_random_confined_params()

    SHOW_PLOT = False
    if SHOW_PLOT:
        if(0):
            # These values are used to get the graph line closer to the plateau
            D_val = 0.2
            R_val= 5.0
        # Generate the confined track
        print("--- PART 1: Visualizing a single trajectory ---")
        confined_track = generate_confined_motion(N_frames, D_val, R_val, dt=time_step)
        # Visualize: theory_slope is set to ~0 to represent the plateau
        # Plateu : The physical limit where the cell can no longer move further away.
        visualize_analysis(confined_track, f"Confined Motion (D={D_val:.2f}, R={R_val:.1f}μm)", theory_slope=0.05, dt=time_step)

    num_samples = 40
    data_generation_to_be_saved(N_frames, time_step, num_samples)

    print("\nAll tasks completed successfully!")
    return(0)

if __name__ == "__main__":
    main()
   