import numpy as np

# 1. Load the file
file_path = 'anomalous_diffusion_dataset.npz'
data = np.load(file_path)

# 2. How "keys" (variable names) are saved inside the archive
print("1. Keys inside the file:", data.files)

# 3. Extract the arrays
X_features = data['X']
y_labels = data['y']
Levy_or_FBM = data['sub_classes']

# 4. Check their SHAPES (This is the most important part for your LSTM!)
print("\n2. Shape of X (Trajectories):", X_features.shape)
print("   -> Format is: (samples, timesteps, features[x,y])")
print("3. Shape of y (Labels):", y_labels.shape, ":", y_labels[0])
print("4. Shape of y (Labels):", Levy_or_FBM.shape, ":", y_labels[0])
print(f"FBM sub-label is {Levy_or_FBM[0]}")
print(f"Levy sub-label is {Levy_or_FBM[int(Levy_or_FBM.shape[0]/2) + 1]}")

data.close()
exit(0)

# 5. Checking the actual numbers which are (X,Y) coordinates
print("\n4. Let's look at the first 5 time steps of our single trajectory:")
# Indexing: [0th sample, first 5 steps, all features(X,Y)]
print(X_features[:, :5, :])

print("\n5. What is the label for this trajectory?")
print(f"Label: {y_labels[0]} (0.0 = Normal Diffusion)")

# ALWAYS close the file when you are done inspecting it
data.close()