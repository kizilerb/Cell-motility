import numpy as np
from fbm import FBM
import matplotlib.pyplot as plt


def get_random_fbm_params():
    random_D_sub = np.random.uniform(0.1, 9.0) # Variance in crowded environment scaling, µm²/hour (Typical slow matrix diffusion)
    alpha_random = np.random.uniform(0.1, 0.9) # Kimmel et al. (2021): α<1.0 
    return random_D_sub, alpha_random


def get_random_levy_params():
    random_mu = np.random.uniform(1.1, 2.5) # Nurzaman et al. (2011) : 1<μ<3
    random_min_step = np.random.uniform(0.01, 0.5) # Resolution tracking/localization precision limit , base step velocity (µm/min)
    return random_mu, random_min_step


def generate_fbm_track(N=2000, alpha=0.5, D=0.5):
	# Generates a sub-diffusive track using Fractional Brownian Motion (Wagner's Anomalous).
	# alpha < 1.0 (Sub-diffusive) ->  It determines the linearity of the motion. 
	hurst = alpha / 2.0 # 2H = alpha , due to FBM function 
	# Generate X and Y(coordinates), function generates a path starting at time 0 -> N-1
	# n->number of increments, starts from zero, length -> total physical time (T) the simulation runs for (1s for each)
	f_gen = FBM(n=N-1, hurst=hurst, length=N, method='daviesharte') #initialisation/starter
	#Davies-Harte produces mathematically exact Fractional Brownian Motion by Fast Fourier Transform which is faster
	x = f_gen.fbm()#implementation
	y = FBM(n=N-1, hurst=hurst, length=N, method='daviesharte').fbm()
	
	# Scale to match diffusion coefficient roughly
	scale = np.sqrt(2 * D) * 5 # # The displacements for x- and y-direction are generated independently and scaled so that:
	# MSD is <r_1^2> = 4 * D * Delta_t, for each dimension 2*D, 5 is to make numbers larger to see the difference since
	# it doesn't matter during the calcultion of MSD (it can be deleted)
	track = np.column_stack((x, y)) * scale
	# scale -> transforms the raw mathematical output into values that represent actual distances (like μm)
    
	# Pick a random microscope tracking error scale (10nm to 100nm)
	noise_sigma = np.random.uniform(0.01, 0.1)
	noise = np.random.normal(0, noise_sigma, size=track.shape)

	track = track + noise
	track = np.insert(track, 0, [0.0, 0.0], axis=0)
	print(f"initial x and y: {track[0,0]}, {track[0,1]} and shape: {track.shape}")

	return (track)


def generate_levy_track(N=2000, mu=2.0, min_step=0.5):
	# Generates a super-diffusive track using Lévy Flights.
	# 1 < mu <= 3 (mu=2 is optimal search since it is median)

	# Inverse transform sampling for Pareto distribution P(l) ~ l^-mu
	u = np.random.uniform(0, 1, size=N) #Small steps are more likely and higher numbers are 1% likely
	# Due to implementation of the probability integration is applied
	# min_step represents the physical scale of the particle's smallest possible movement or the "localization precision" limit of the microscope.
	step_lengths = min_step * (u ** (-1 / (mu - 1))) #l=u^(−1/(μ−1))
	
	MAX_BIOLOGICAL_JUMP = 100.0  # Maximum biological speed limit (µm)
	step_lengths = np.clip(step_lengths, a_min=min_step, a_max=MAX_BIOLOGICAL_JUMP)
	# Cap maximum jump at 100 µm per 10-minute frame (~0.16 µm/sec). 
	# This simulates the physical upper speed limit of a generalized motile mammalian 
	# cell (e.g., a searching macrophage), preventing mathematically infinite teleportation 
	# while preserving the characteristic "search-and-burst" dynamics of a Lévy flight.

	angles = np.random.uniform(0, 2*np.pi, size=N)
	
	steps_x = step_lengths * np.cos(angles)
	steps_y = step_lengths * np.sin(angles)
	
	track_x = np.cumsum(steps_x)
	track_y = np.cumsum(steps_y)

	track = np.column_stack((track_x, track_y))
	# Pick a random microscope tracking error scale (10nm to 100nm)
	noise_sigma = np.random.uniform(0.01, 0.1)
	noise = np.random.normal(0, noise_sigma, size=track.shape)

	track = track + noise
	track = np.insert(track, 0, [0.0, 0.0], axis=0)

	print(f"initial x and y: {track[0,0]}, {track[0,1]} and shape: {track.shape}")
	return (track)


def calculate_msd(track, time_step=1.0):
	#Returns lags and MSD values for a given track.
	x = track[:, 0]
	y = track[:, 1]

	N = len(track)
	max_lag = int(N // 4)
	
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
	# Calculates MSD and plots both Trajectory and MSD Graph in one row.
	lags, msd = calculate_msd(track)
	
	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
	
	# --- Plot 1: Trajectory ----------
	ax1.plot(track[:, 0], track[:, 1], alpha=0.7, lw=1)
	# Mark the points of the cell location for the beginning(green) and end(red)
	ax1.scatter(track[0, 0], track[0, 1], c='green', label='Start')
	ax1.scatter(track[-1, 0], track[-1, 1], c='red', marker='x', label='End')
	ax1.set_title(f"Trajectory: {title}")
	ax1.set_xlabel("X")
	ax1.set_ylabel("Y")
	ax1.axis('equal')
	ax1.legend()

	# --- Plot 2: MSD -------------
	ax2.loglog(lags, msd, '.-', alpha=0.6, label='Data MSD')
	
	# Reference Slope Line
	# fit_line = A * t^slope
	brownian_line = msd[0] * (lags / lags[0])**1.0
	ax2.loglog(lags, brownian_line, color='grey', linestyle='--', alpha=0.5, label='Normal (Slope=1.0)')

	fit_line = msd[0] * (lags / lags[0])**theory_slope
	ax2.loglog(lags, fit_line, 'r--', label=f'Ref. Slope ({theory_slope:.2f})')
	
	ax2.set_title(f"MSD (Log-Log): {title}")
	ax2.set_xlabel("Time Lag (tau)")
	ax2.set_ylabel("Mean Squared Displacement")
	ax2.legend()
	ax2.grid(True, which="both", alpha=0.3)

	plt.tight_layout()
	plt.show()


def generate_multiple_trajectories_fbm(num_samples, N_steps):
	print(f"Generating {num_samples} fBm (Sub-diffusive) trajectories...")
	all_trajectories = []
	for i in range(num_samples):
		D_val, alpha_val = get_random_fbm_params()
		single_track = generate_fbm_track(N=N_steps, alpha=alpha_val, D=D_val)
		all_trajectories.append(single_track)
		print(f"Levy Track sample num {i + 1} is being generated.")
	return np.array(all_trajectories)


def generate_multiple_trajectories_levy(num_samples, N_steps):
	print(f"Generating {num_samples} Lévy Flight trajectories...")
	all_trajectories = []
	for i in range(num_samples):
		mu_val, min_step_val = get_random_levy_params()
		single_track = generate_levy_track(N=N_steps, mu=mu_val, min_step=min_step_val)
		all_trajectories.append(single_track)
		print(f"Levy Track sample num {i + 1} is being generated.")
	return np.array(all_trajectories)


def data_generation_to_be_saved(N_steps, num_samples):
    print("\n--- PART 2: Generating Combined Anomalous Dataset for LSTM ---")
    
    # Both types of data are generated separately
    fbm_dataset = generate_multiple_trajectories_fbm(num_samples, N_steps)
    levy_dataset = generate_multiple_trajectories_levy(num_samples, N_steps)
    
    # Integrate both data sets into one tensor (np.vstack appends after each other vertically)
    # New size: (2000, 1001, 2)
    combined_trajectories = np.vstack((fbm_dataset, levy_dataset))
    
    # All of them are labeled as Class 3 (Anomalous)
    main_labels = np.full(2 * num_samples, 3) 
    
    # Sub-labels (For me): fBm is 0, Lévy is 1
    fbm_sub_labels = np.zeros(num_samples)
    levy_sub_labels = np.ones(num_samples)
    # These are also concatenated to have a labeled 2000 motions data for anomalous
    sub_labels = np.concatenate((fbm_sub_labels, levy_sub_labels))
    
    np.savez_compressed('../Data_Sets/anomalous_diffusion_dataset1.npz', 
                        X=combined_trajectories, 
                        y=main_labels, 
                        sub_classes=sub_labels)
    
    print(f"Dataset successfully saved! Total tracks: {len(combined_trajectories)}")
    print("LSTM will classify all of them as Class 3, but you can track them using 'sub_classes'.")


def main():

	N_steps = 144
	SHOW_PLOT = False # Toggle this to True if you want to see the plots
    
	if SHOW_PLOT:
		print("--- 1. Generating Anomalous Diffusion (fBm) ---")

		# D_range and random_D_sub = Min and Max Diffusion Coefficient from Dosset et al.
		# getting an alpha value that is alpha<1 for anomalous range 
		random_D_sub, alpha_random = get_random_fbm_params()

		fbm_track = generate_fbm_track(N=N_steps, alpha=alpha_random, D = random_D_sub)
		#theory slope is used to show how much the particle "deviates" from the standard Brownian model (gaussian random walk).
		visualize_analysis(fbm_track, f"fBm (Sub-diffusive, alpha={alpha_random:.2f}, D={random_D_sub:.2f})", theory_slope=alpha_random)
		
		print("\n--- 2. Generating Lévy Flight ---")

		# Randomize the scale and mu for Lévy tracks, 1<mu<3 the range is given in Nurzaman et. al
		# bridge the gap between the camera's minimum detection limit (localization precision) and the physical boundaries of a cell, Range: 0.01 to 0.5 micrometers
		random_mu, random_min_step = get_random_levy_params()

		levy_track = generate_levy_track(N=N_steps, mu=random_mu, min_step=random_min_step)
		# theory slope is used to show how much the particle "deviates" from the standard Brownian model.
		visualize_analysis(levy_track, f"Lévy Flight (Super-diffusive, mu={random_mu:.2f}, min step= {random_min_step:.2f})", theory_slope=3-random_mu)
	
	num_samples = 20
	data_generation_to_be_saved(N_steps, num_samples)
	print("\nAll tasks completed successfully!")
	

if __name__ == "__main__":
	main()

#"Verification Script" that calculates the average slope of 100 tracks for the ranges might be a good approach.