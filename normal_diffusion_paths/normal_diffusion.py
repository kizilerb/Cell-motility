import numpy as np
import matplotlib.pyplot as plt
import sys

def get_random_D():
    """
    Returns a randomized Diffusion Coefficient (D) within a biologically realistic range.
    This ensures data diversity (variance) for the LSTM model.
    """
    # Returns a randomized Diffusion Coefficient (D) between 0.1 and 50.0.
    # In the context of Whole Cell Motility, this range represents µm²/hour.
    # Scale is defined by using references and also high max due to prevent AI training shortcut
    return np.random.uniform(0.1, 50.0)

def calculate_step_length(D, dt):
    # D scale is 0.1 - 50.0 (Unit: µm²/hour )
    # D value is converted into µm²/sec for the formula to work correctly
    D = D / 3600.0  # 1 saat = 3600 saniye

    sigma = np.sqrt(2 * D * dt) #Small steps are very likely, huge steps are very unlikely. Specific to normal diffusion 
    #2 is used instead of 4 (which is showed in the paper) to make the sigma suitable for
    #rayleigh distribution that uses 2sigma for calculation)
    u = np.random.rayleigh(scale=sigma) #Getting u value for the specific step. density Fd as described by Michalet
    # the distribution of the magnitude of a two-dimensional random vector whose coordinates are independent
    # identically distributed, mean 0 normal variables. The probability density function for the Rayleigh distribution.
    return u #Fd(u) density step length value


def get_direction(cur_x, cur_y, u):
    angle = np.random.uniform(0, 2 * np.pi) #Uniform distribution from 0 to 360 degrees (2π).

    #Convert from Polar to coordinates (X/Y) by splitting the total length by using random angle 
    dx = u * np.cos(angle)
    dy = u * np.sin(angle)
    return(cur_x + dx, cur_y + dy)


def run_simulation(steps, D, time_step):
    print("Processing simulation for f{steps} steps...")


    #list initialisation
    x_positions = [0.0]
    y_positions = [0.0]
    #location initialisation
    x, y = 0.0, 0.0
    #loop for each step 
    for i in range(steps):
        Fd_u = calculate_step_length(D, time_step)
        x, y = get_direction(x, y, Fd_u) #the current positions are updated

        #the coordinates of the latest steps are added to the lists
        x_positions.append(x) 
        y_positions.append(y)



    # Pick a random microscope tracking error scale (10nm to 100nm)
    noise_sigma = np.random.uniform(0.01, 0.1) 
    
    # Generate random noise for all steps at once
    x_noise = np.random.normal(0, noise_sigma, size=len(x_positions))
    y_noise = np.random.normal(0, noise_sigma, size=len(y_positions))
    
    # Add noise directly to the positions and convert them back to native Python lists
    noisy_x_positions = (np.array(x_positions) + x_noise).tolist()
    noisy_y_positions = (np.array(y_positions) + y_noise).tolist()
    
    noisy_x_positions[0] = 0.0
    noisy_y_positions[0] = 0.0

    # Return the exact tuple format your other scripts expect!
    print(f"Total steps saved: {len(noisy_x_positions)}")
    print(f"Initial location: {noisy_x_positions[0]}, {noisy_y_positions[0]}")
    print(f"Final location: {noisy_x_positions[-1]}, {noisy_y_positions[-1]}")
    return (noisy_x_positions, noisy_y_positions)


def calculate_msd(x_pos, y_pos, time_step):
    x = np.array(x_pos)
    y = np.array(y_pos)

    N = len(x) #how many frames there are 
    max_lag = int(N * 0.25) # to avoid the noise all of the steps wont be taken, but the taken range can be changed.

    lags_time = [] # X-axis (Time in seconds / time lag)
    msd_values = [] # Y-axis (Micrometers squared)

    print(f"Calculating MSD with {max_lag} max lag..")

    for n in range(1, max_lag):
        # Create shifted arrays to compare i vs i+n
        diff_x = x[n:] - x[:-n]
        diff_y = y[n:] - y[:-n]

        #Square the displacements (The "Squared" part of MSD) : Euclidean distance and To stop Negatives from Ccnceling Positives -> right left on the axis
        squared_dist = diff_x**2 + diff_y**2
        #Taking the mean after getting squared value -> get a singular valid value
        msd = np.mean(squared_dist)
        msd_values.append(msd)
        #Lag time creation for the Y-axis
        lags_time.append(n * time_step)
    return lags_time, msd_values


def visualisation_with_msd(x_pos, y_pos, time_lags, msd_vals):
    # Figure for the subplots
    plt.figure(figsize=(12, 5))

    # --- PLOT 1: The Trajectory ----------------
    plt.subplot(1, 2, 1)
    plt.plot(x_pos, y_pos, color='black', alpha=0.6, linewidth=1)
    
    # Mark Start (Green) and End (Red)
    plt.scatter(x_pos[0], y_pos[0], color='green', s=100, label='Start') 
    plt.scatter(x_pos[-1], y_pos[-1], color='red', s=100, label='End')
    
    plt.title("2D Particle Trajectory")
    plt.xlabel("Position X (µm)")
    plt.ylabel("Position Y (µm)")
    plt.legend()
    plt.axis('equal') # Important! Keeps the aspect ratio square so the path isn't distorted
    plt.grid(True, alpha=0.3)

    # --- PLOT 2: The MSD Curve (The Physics Check) -----------------------------
    plt.subplot(1, 2, 2)
    plt.plot(time_lags, msd_vals, 'b.-', markersize=8) 
    
    plt.title("Mean Squared Displacement (MSD)")
    plt.xlabel("Time Lag $\Delta t$ (s)")
    plt.ylabel("MSD ($\mu m^2$)")
    plt.grid(True)
    
    # This helps to verify if the simulation is working
    plt.text(0.05, 0.9, "If Linear = Normal Diffusion", transform=plt.gca().transAxes, color='green')
    plt.text(0.05, 0.85, "If Curve Up = Directed", transform=plt.gca().transAxes, color='red')
    plt.text(0.05, 0.8, "If Flat = Confined", transform=plt.gca().transAxes, color='orange')

    plt.tight_layout()
    plt.show()


def msd_related_visualisation(N,time_step,D):
    print("--- PART 1: Visualizing a single trajectory ---")
    coor_x, coor_y = run_simulation(N, D, time_step)
    lags_time, msd_values = calculate_msd(coor_x, coor_y, time_step) #MSD CALCULATION IS NEEDED TO SEE THE RATE OF THE DISPLACEMENT THE CURVE HELPS TO DECIDE ON 
    #WHICH TYPE OF DIFFUSION THE CELL MAKES 
    visualisation_with_msd(coor_x, coor_y, lags_time, msd_values) #Normal diffusion visualisation of each location throughout the time
    print("Done succesfully, returning...")
    return(0)


def generate_multiple_trajectories(num_trajectories, steps, time_step):
    """
    Generates a specified number of normal diffusion trajectories using the existing run_simulation function.
    Formats the output into a 3D NumPy array suitable for Deep Learning (LSTM) training.
    
    Array Shape: (samples, timesteps, features) -> (num_trajectories, steps + 1, 2)
    """
    print(f"Generating {num_trajectories} trajectories...")
    
    all_trajectories = [] # List to hold all generated tracks
    
    for i in range(num_trajectories):
        # 1. Call your exact existing function without any changes
        coor_x, coor_y = run_simulation(steps, get_random_D(), time_step)
        
        # 2. Combine the separate X and Y lists into a single 2D array for this specific track
        # np.column_stack takes [x1, x2...] and [y1, y2...] and makes [[x1, y1], [x2, y2]...]
        single_track = np.column_stack((coor_x, coor_y))
        
        # 3. Add this track to our main dataset list
        all_trajectories.append(single_track)
        
    # 4. Convert the entire list of tracks into a 3D NumPy array
    final_dataset = np.array(all_trajectories)
    
    print(f"Successfully generated dataset with shape: {final_dataset.shape}")
    return final_dataset


def data_generation_to_be_saved(N,time_step,num_samples):

    print("\n--- PART 2: Generating dataset for LSTM ---")
    dataset_array = generate_multiple_trajectories(num_samples, N, time_step)

    # Creating dummy labels for Normal Diffusion (Let's say Normal Diffusion = Class 0)
    labels = np.zeros(num_samples) 
    
    # Saving it
    np.savez_compressed('../Data_Sets/normal_diffusion_dataset.npz', X=dataset_array, y=labels)
    """Capital X (Matrix): Represents all the Input Features, the entire 3D array of movements.
    Lowercase y (Vector): Represents the Output / Labels / Targets, the 0 for normal diffusion."""
    print("Dataset saved and ready for LSTM!")

def main():
    N = 144                  # 24-hour observation window (optimized sequence length for LSTM)
    time_step = 10 * 60      # 10 minutes = 600 seconds (temporal resolution / time interval between frames)
    D = get_random_D()# speed (micrometers^2 / second) will be changed into real cell values
    #also the range of the real cell values can be given and randomly selected for each run to create more accurate data

    #This is aimed to see and generate one trajectory and its MSD plot, if you don't want that please make it a comment line.
    msd_related_visualisation(N,time_step,D) 

    num_samples = 40 # Generate 1000 separate trajectories!
    data_generation_to_be_saved(N,time_step,num_samples)

    
   

if __name__ == "__main__":
    main()

#NOTES:
# If this is a valid data then the next data that will be created are for:
# Calculate_step length and get direction functions can be integrated before adding the functions for other movements.
# Scale of randomized D value should be changed according to the research.