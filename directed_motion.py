import numpy as np
import matplotlib.pyplot as plt


def generate_directed_motion_hybrid(N, v, D, dt=1.0, omega=0.02):
    #D: Diffusion coefficient for noise
    #omega: Angular velocity (set small for persistent cell crawling), maybe randomize it btw 0 - 0.05

    # ------------ 1. Pure Active Component (Wagner Logic) -------------
    active_x = np.zeros(N)
    active_y = np.zeros(N)
    theta = np.random.uniform(0, 2 * np.pi)
    
    for i in range(1, N):
        # Update orientation with a small change (omega), Adding small Gaussian noise to the angle for a more natural crawl
        theta += omega * dt + np.random.normal(0, 0.05) 
        # "The active motion displacements di were calculated using the velocityc v and the time lag": 
        active_x[i] = active_x[i-1] + v * dt * np.cos(theta) #Directions are also added into the original equation 
        active_y[i] = active_y[i-1] + v * dt * np.sin(theta)
        
    # -------- 2. Pure Normal Diffusion Part - Wagner Logic ----------------------
    sigma = np.sqrt(2 * D * dt)
    nd_x = np.cumsum(np.random.normal(0, sigma, N)) #creating normal diffusion/motion steps by using gaussian curve
    nd_y = np.cumsum(np.random.normal(0, sigma, N))
    
    # ------ 3. Pairwise Summation ---------------
    final_x = active_x + nd_x # Sum of active and normal motions as Wagner proposed
    final_y = active_y + nd_y
    
    return np.column_stack((final_x, final_y))

def calculate_msd(trajectory, time_step=1.0):
    """Calculates Mean Squared Displacement using the shifted array method."""
    x = trajectory[:, 0]
    y = trajectory[:, 1]
    N = len(x)
    max_lag = N // 3
    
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
    #Plots Trajectory and Log-Log MSD with Normal and Theory reference lines.
    lags, msd = calculate_msd(track)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot 1 - Trajectory
    ax1.plot(track[:, 0], track[:, 1], alpha=0.7, lw=1)
    ax1.scatter(track[0, 0], track[0, 1], c='green', label='Start')
    ax1.scatter(track[-1, 0], track[-1, 1], c='red', marker='x', label='End')
    ax1.set_title(f"Trajectory: {title}")
    ax1.set_xlabel("X (μm)")
    ax1.set_ylabel("Y (μm)")
    ax1.axis('equal')
    ax1.legend()

    # Plot 2 -  MSD (Log-Log)
    ax2.loglog(lags, msd, '.-', alpha=0.6, label='Data MSD')
    
    # Baseline - Normal Diffusion (Slope = 1.0)
    brownian_line = msd[0] * (lags / lags[0])**1.0
    ax2.loglog(lags, brownian_line, color='grey', linestyle='--', alpha=0.5, label='Normal (Slope=1.0)')

    # Theory: Directed Motion (Slope = 2.0)
    # A slope of 2.0 is much steeper. It shows that for every 10x increase in time, the displacement increases by 100x 10^2
    # While normal diffusion is 10^1, so theory slope for DM is 2.
    fit_line = msd[0] * (lags / lags[0])**theory_slope
    ax2.loglog(lags, fit_line, 'r--', label=f'Theory Ref ({theory_slope:.2f})')
    
    ax2.set_title(f"MSD (Log-Log): {title}")
    ax2.set_xlabel("Time Lag (tau)")
    ax2.set_ylabel("MSD (μm²)")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.show()

def main():
    # Parameters following your biological scale (0.01 to 0.5 μm range logic)
    N_steps = 2000
    V_val = np.random.uniform(0.1, 0.5)  # Velocity in μm/s active transport range is used for now - chemotactic or haptotactic drive
    D_val = np.random.uniform(0.01, 0.05) # Small diffusion noise - Protrusive Noise
    omega_random = np.random.uniform(0, 0.05)
    T = N_steps * 1.0 # Total duration

    # Generate the directed track
    directed_track = generate_directed_motion_hybrid(N_steps, V_val, D_val,omega=omega_random)
    
    # Calculate Wagner's Ratio R -> DM equation 11th in simulations part
    R_ratio = (V_val**2 * T) / (4 * D_val)

    # Visualize: Theory slope for Directed Motion is always 2.0
    visualize_analysis(directed_track, f"Hybrid Wagner (R={R_ratio:.2f})", theory_slope=2.0)


if __name__ == "__main__":
    main()

