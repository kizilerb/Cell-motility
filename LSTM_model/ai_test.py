import numpy as np
import torch
import torch.nn as nn
import os

# 1. DEFINE THE MODEL SHAPE
class CellMotilityLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        # Input=2, Hidden=64, Layers=2
        self.lstm = nn.LSTM(2, 64, 2, batch_first=True)
        # Output=4 classes
        self.fc = nn.Linear(64, 4)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# 2. SETUP HARDWARE & LOAD WEIGHTS (THE FIX IS HERE)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = CellMotilityLSTM().to(device)

# THE FIX: Added weights_only=False to bypass PyTorch 2.6 security block
model.load_state_dict(torch.load('./trajectory_lstm_weights_92percent.pth', map_location=device, weights_only=False))
model.eval() # Turn on evaluation mode

# 3. LOAD EXACTLY ONE TRAJECTORY
file_path = '../normal_diffusion_paths/normal_diffusion_dataset1.npz'
test_file = np.load(file_path)
sample_array = test_file['X'][0].reshape(1, 145, 2) # Reshape for 1 batch
test_file.close()

# 4. MAKE PREDICTION
tensor_data = torch.tensor(sample_array, dtype=torch.float32).to(device)
with torch.no_grad():
    prediction = model(tensor_data)
    _, selected_class = torch.max(prediction, 1)

classes = ['Normal', 'Directed', 'Confined', 'Anomalous']
print(f"👉 AI PREDICTION: {classes[selected_class.item()]}")