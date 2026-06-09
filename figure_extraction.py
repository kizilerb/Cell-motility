import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ==========================================
# 1. CONFIGURATION & FILE PATHS
# ==========================================
FILE_NORMAL    = './Data_Sets/normal_diffusion_dataset.npz'
FILE_CONFINED  = './Data_Sets/confined_diffusion_dataset.npz'
FILE_DIRECTED  = './Data_Sets/directed_motion_dataset1.npz'
FILE_ANOMALOUS = './Data_Sets/anomalous_diffusion_dataset1.npz'

confinement_radius = 25  # µm

def load_tracks(filepath):
    try:
        data = np.load(filepath)
        # Assuming the tracks are stored under a key, or it's a single array
        key = data.files[0]
        return data[key]
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

# ==========================================
# 2. HELPER FUNCTION: FIXED ISOTROPIC SUBPLOT
# ==========================================
def setup_thesis_subplot(ax, title, data_slice, fallback_limit=150, show_circle=True, radius=25):
    """
    Formats individual subplots using dynamic bounding boxes with custom padding.
    Enforces a strict isotropic square aspect ratio to eliminate geometric distortion.
    """
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    
    # CRITICAL FIX: 'adjustable=box' forces the subplot boundary to stay square, 
    # ensuring circles look like true circles, not ellipses.
    ax.set_aspect('equal', adjustable='box') 
    
    ax.grid(True, linestyle=':', color='gray', alpha=0.5)
    ax.set_xlabel('X position (µm)', fontsize=10)
    ax.set_ylabel('Y position (µm)', fontsize=10)
    
    if data_slice is not None and len(data_slice) > 0:
        x_min, x_max = np.min(data_slice[:, :, 0]), np.max(data_slice[:, :, 0])
        y_min, y_max = np.min(data_slice[:, :, 1]), np.max(data_slice[:, :, 1])
        
        # Add 15% margin padding
        x_pad = (x_max - x_min) * 0.15 if x_max != x_min else 10
        y_pad = (y_max - y_min) * 0.15 if y_max != y_min else 10
        
        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
    else:
        ax.set_xlim(-fallback_limit, fallback_limit)
        ax.set_ylim(-fallback_limit, fallback_limit)
        
    # Draw Origin
    ax.plot(0, 0, 'k+', markersize=8, alpha=0.7)

    # Draw Confinement Ring
    if show_circle:
        circle = plt.Circle((0, 0), radius, color='black', fill=False, linewidth=1.5, linestyle='--')
        ax.add_patch(circle)
        ax.text(radius * 0.05, radius * 1.05, f'R = {radius} µm', fontsize=9, color='black', fontweight='semibold')

# ==========================================
# 3. MAIN EXECUTION PIPELINE
# ==========================================
def main():
    print("Loading datasets...")
    data_normal = load_tracks(FILE_NORMAL)
    data_confined = load_tracks(FILE_CONFINED)
    data_directed = load_tracks(FILE_DIRECTED)
    data_anomalous = load_tracks(FILE_ANOMALOUS)

    if any(d is None for d in [data_normal, data_confined, data_directed, data_anomalous]):
        print("Error: One or more datasets are missing. Please check your file paths.")
        return

    print("Generating high-resolution thesis figure...")
    
    # Adjusted figsize to be more vertical (14x12) so square subplots fit perfectly
    fig = plt.figure(figsize=(14, 12))
    gs = gridspec.GridSpec(2, 6, figure=fig)
    gs.update(wspace=0.4, hspace=0.4)

    # Subplot assignments
    ax_norm = fig.add_subplot(gs[0, 0:2])
    ax_dir  = fig.add_subplot(gs[0, 2:4])
    ax_conf = fig.add_subplot(gs[0, 4:6])
    ax_fbm  = fig.add_subplot(gs[1, 1:3])
    ax_levy = fig.add_subplot(gs[1, 3:5])

    cmap = plt.get_cmap('tab20')

    # --- Panel 1: Normal Diffusion ---
    setup_thesis_subplot(ax_norm, "Normal Diffusion", data_slice=data_normal[:10], show_circle=False)
    for i in range(10):
        ax_norm.plot(data_normal[i][:, 0], data_normal[i][:, 1], color=cmap(i), alpha=0.8, linewidth=1.2)

    # --- Panel 2: Directed Motion ---
    setup_thesis_subplot(ax_dir, "Directed Motion", data_slice=data_directed[:10], show_circle=False)
    for i in range(10):
        ax_dir.plot(data_directed[i][:, 0], data_directed[i][:, 1], color=cmap(i), alpha=0.8, linewidth=1.2)

    # --- Panel 3: Confined Motion ---
    setup_thesis_subplot(ax_conf, "Confined Motion", data_slice=data_confined[:10], show_circle=True, radius=confinement_radius)
    for i in range(10):
        ax_conf.plot(data_confined[i][:, 0], data_confined[i][:, 1], color=cmap(i), alpha=0.8, linewidth=1.2)

    # --- Panel 4: Anomalous Motion (fBm) ---
    setup_thesis_subplot(ax_fbm, "Anomalous Motion (fBm)", data_slice=data_anomalous[:10], show_circle=False)
    for i in range(10): 
        ax_fbm.plot(data_anomalous[i][:, 0], data_anomalous[i][:, 1], color=cmap(i), alpha=0.8, linewidth=1.2)

    # --- Panel 5: Anomalous Motion (Lévy Walk) ---
    setup_thesis_subplot(ax_levy, "Anomalous Motion (Lévy Walk)", data_slice=data_anomalous[10:20], show_circle=False)
    for i in range(10, 20): 
        ax_levy.plot(data_anomalous[i][:, 0], data_anomalous[i][:, 1], color=cmap(i), alpha=0.8, linewidth=1.2)

    plt.suptitle('Cell Motility Trajectories by Sub-Class', fontsize=16, fontweight='bold', y=0.98)
    
    output_filename = "Final_Motility_Figure_5Panels.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Success! Scaled figure saved as {output_filename}")
    
    plt.show()

if __name__ == '__main__':
    main()