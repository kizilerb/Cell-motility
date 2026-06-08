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

# 2. SETUP HARDWARE & LOAD WEIGHTS
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = CellMotilityLSTM().to(device)

# THE FIX: Added weights_only=False to bypass PyTorch 2.6 security block
model.load_state_dict(torch.load('./trajectory_lstm_weights_74percent.pth', map_location=device, weights_only=False))
model.eval() # Turn on evaluation mode

# 3. LOAD EXACTLY ONE TRAJECTORY
file_path = '../Data_Sets/normal_diffusion_dataset.npz'
test_file = np.load(file_path)
selected_array = test_file['X'][:] # Tüm verileri veya bir kısmını çekiyoruz
test_file.close()

# =====================================================================
# 🌟 CRITICAL FIX: Normalization (Feature Decoupling) for Inference
# Model eğitilirken bu adımlardan geçtiği için test ederken de geçmek zorunda!
# =====================================================================
print("-> Applying Origin-Centering and Unit Variance Scaling to Test Data...")

# Adım 1: Her yörüngeyi kendi başlangıç noktasına (0,0) sabitle
X_centered = selected_array - selected_array[:, 0:1, :]

# Adım 2: Adım farklarını (hız vektörlerini) bul
steps = np.diff(X_centered, axis=1)

# Adım 3: Her yörünge için ayrı ayrı standart sapma hesapla (shape: [num_samples, 1, 1])
track_std = np.std(steps, axis=(1, 2), keepdims=True)

# Adım 4: Yörüngeleri kendi standart sapmalarına bölerek varyansı 1.0'e eşitle
sample_array = X_centered / (track_std + 1e-8)
# =====================================================================

# 4. MAKE PREDICTION WITH NORMALIZED DATA
tensor_data = torch.tensor(sample_array, dtype=torch.float32).to(device)
with torch.no_grad():
    prediction = model(tensor_data)
    _, selected_classes = torch.max(prediction, 1)

classes = ['Normal', 'Directed', 'Confined', 'Anomalous']
print(f"\n🤔 Asking the model... And here are the answers:")

# .cpu() ensures it works even if the tensor is on the GPU (MPS)
# .numpy() converts the tensor into a standard array we can loop over
results = selected_classes.cpu().numpy()

for i, class_idx in enumerate(results):
    print(f"👉 Trajectory {i+1}: {classes[class_idx]}")