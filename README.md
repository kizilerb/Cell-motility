# Cell Motility Classification (PyTorch LSTM)

A Python and PyTorch deep learning project developed for my undergraduate thesis at Istanbul Technical University (*Deep Learning-Based Classification of Cell Motility Phenotypes Using Synthetic Trajectories*). It generates synthetic 2D single-particle tracking trajectories across four motility phenotypes and trains an LSTM classifier to distinguish them from raw `(x, y)` coordinate sequences.

## Motility Classes
```text
| `0` | Normal Diffusion | Unrestricted Brownian random walk
| `1` | Directed Motion | Active drift velocity combined with random diffusion (validated via Wagner Hybrid R-ratio)
| `2` | Confined Diffusion | Brownian motion reflecting inside a circular boundary radius
| `3` | Anomalous Diffusion | Sub-diffusive Fractional Brownian Motion (fBm) and super-diffusive Lévy flights

Simulated tracks are generated with randomized parameter ranges and Gaussian localization noise to mimic real microscopy tracking errors.
```
## Repository Structure

```text
.
├── Data_Sets/               # Consolidated .npz datasets ready for training and testing
├── LSTM_model/              # Model training, evaluation scripts, and saved weights (.pth)
├── anomalous_motion_paths/  # Anomalous diffusion simulator, inspector, and datasets
├── confined_motion_paths/   # Confined diffusion simulator, inspector, and dataset
├── directed_motion_paths/   # Directed motion simulator, inspector, and dataset
├── normal_diffusion_paths/  # Normal diffusion simulator, inspector, and dataset
├── figure_extraction.py     # Trajectory and MSD plotting utilities
└── .gitignore
```

## Baseline Results

Evaluated across 2,000 unseen test trajectories (500 per class, 80:20 stratified split) using broad, species-agnostic parameter ranges:

* **Overall Accuracy:** `74.20%` (`trajectory_lstm_weights_74perc...`)
* **Directed Motion:** `0.96` precision / `0.87` recall / `0.91` F1
* **Confined Diffusion:** `0.82` precision / `0.78` recall / `0.80` F1
* **Normal Diffusion:** `0.57` precision / `0.85` recall / `0.68` F1
* **Anomalous Diffusion:** `0.72` precision / `0.47` recall / `0.57` F1

Most misclassifications occurred between *Anomalous* and *Normal* tracks (181/500), where high-exponent fBm ($\alpha = 0.90$) mathematically converges toward standard Brownian motion.

## Usage
```bash
# 1. Generate or inspect trajectories for a specific class
python normal_diffusion_paths/normal_diffusion.py
python normal_diffusion_paths/inspect_data_file_normal.py

# 2. Train the LSTM classifier
python LSTM_model/lstm_model_training.py

# 3. Evaluate saved weights
python LSTM_model/ai_test.py

# 4. Generate trajectory and MSD plots
python figure_extraction.py
```

## Planned Refactoring & Roadmap

* **Package Cleanup:** Consolidate the four separate `*_paths/` simulators and `inspect_data_file*.py` scripts into a single modular Python package with a unified CLI, and remove duplicated `.npz` files.
* **Non-Destructive Data Generation:** Add explicit `--output-dir`, `--seed`, and parameter flags instead of overwriting `.npz` files in place.
* **Testing:** Add `pytest` unit tests covering tensor shapes, boundary reflection constraints, and Wagner R-ratio checks.
* **Species / Cell-Type Profiles:** Replace overly broad parameter intervals with config-driven presets calibrated for specific cell types or experimental setups.
* **Motility Change-Point Detection:** Extend the model from whole-track classification to frame-level segmentation (BiLSTM) to detect when a cell switches motility modes mid-recording.
