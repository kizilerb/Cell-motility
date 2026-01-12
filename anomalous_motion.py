import numpy as np
from fbm import FBM
import matplotlib.pyplot as plt


def generate_fbm_track(N=2000, alpha=0.5, D=0.5):
	#Generates a sub-diffusive track using Fractional Brownian Motion (Wagner's Anomalous).
	#alpha < 1.0 (Sub-diffusive) ->  It determines the linearity of the motion. 
	hurst = alpha / 2.0 # 2H = alpha , due to FBM function 
	# Generate X and Y(coordinates), function generates a path starting at time 0 -> N-1
	#n->number of increments, starts from zero, length -> total physical time (T) the simulation runs for (1s for each)
	f_gen = FBM(n=N-1, hurst=hurst, length=N, method='daviesharte') #initialisation/starter
	#Davies-Harte produces mathematically exact Fractional Brownian Motion by Fast Fourier Transform which is faster
	x = f_gen.fbm()#implementation
	y = FBM(n=N-1, hurst=hurst, length=N, method='daviesharte').fbm()
	
	# Scale to match diffusion coefficient roughly
	scale = np.sqrt(2 * D) * 5 # # The displacements for x- and y-direction are generated independently and scaled so that:
	# MSD is <r_1^2> = 4 * D * Delta_t, for each dimension 2*D, 5 is to make numbers larger to see the difference since
	#it doesn't matter during the calcultion of MSD (it can be deleted)

	#scale -> transforms the raw mathematical output into values that represent actual distances (like μm)
	return np.column_stack((x, y)) * scale


def generate_levy_track(N=2000, mu=2.0, min_step=0.5):
	#Generates a super-diffusive track using Lévy Flights.
	#1 < mu <= 3 (mu=2 is optimal search since it is median)

	# Inverse transform sampling for Pareto distribution P(l) ~ l^-mu
	u = np.random.uniform(0, 1, size=N) #Small steps are more likely and higher numbers are 1% likely
	# Due to implementation of the probability integration is applied
	#min_step represents the physical scale of the particle's smallest possible movement or the "localization precision" limit of the microscope.
	step_lengths = min_step * (u ** (-1 / (mu - 1))) #l=u^(−1/(μ−1))
	
	angles = np.random.uniform(0, 2*np.pi, size=N)
	
	steps_x = step_lengths * np.cos(angles)
	steps_y = step_lengths * np.sin(angles)
	
	track_x = np.cumsum(steps_x)
	track_y = np.cumsum(steps_y)
	return np.column_stack((track_x, track_y))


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
	#Calculates MSD and plots both Trajectory and MSD Graph in one row.
	lags, msd = calculate_msd(track)
	
	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
	
	# --- Plot 1: Trajectory ----------
	ax1.plot(track[:, 0], track[:, 1], alpha=0.7, lw=1)
	#Mark the points of the cell location for the beginning(green) and end(red)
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



def main():
	print("--- 1. Generating Anomalous Diffusion (fBm) ---")

	D_range = (0.1, 9.0)  # Min and Max Diffusion Coefficient from Dosset et al.
	random_D_sub = np.random.uniform(*D_range)

	# getting an alpha value that is alpha<1 for anomalous range 
	alpha_random = np.random.uniform(0.1, 0.9) 

	fbm_track = generate_fbm_track(N=500, alpha=alpha_random, D = random_D_sub)
	#theory slope is used to show how much the particle "deviates" from the standard Brownian model (gaussian random walk).
	visualize_analysis(fbm_track, f"fBm (Sub-diffusive, alpha={alpha_random:.2f}, D={random_D_sub:.2f})", theory_slope=alpha_random)
	
	print("\n--- 2. Generating Lévy Flight ---")
	# Randomize the scale and mu for Lévy tracks
	random_mu = np.random.uniform(1.1, 2.5) # 1<mu<3 the range is given in Nurzaman et. al
	#bridge the gap between the camera's minimum detection limit (localization precision) and the physical boundaries of a cell
	random_min_step = np.random.uniform(0.01, 0.5) # Range: 0.01 to 0.5 micrometers
	levy_track = generate_levy_track(N=500, mu=random_mu, min_step=random_min_step)

	#theory slope is used to show how much the particle "deviates" from the standard Brownian model.
	visualize_analysis(levy_track, f"Lévy Flight (Super-diffusive, mu={random_mu:.2f}, min step= {random_min_step:.2f})", theory_slope=3-random_mu)

if __name__ == "__main__":
	main()

#"Verification Script" that calculates the average slope of 100 tracks for the ranges might be a good approach.