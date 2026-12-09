import matplotlib.pyplot as plt
import numpy as np
import glob
from pathlib import Path
from display_functions import prepare_snapshot_data

def exact_function(x_coordinate, y_coordinate, physical_grid_width, physical_grid_height, current_time):
    """ Calculates the exact By field value at a given coordinate """

    by_amplitude = 1.0 # note that these by_amplitude, resistivity, kx and ky values must be identical to what is defined within the decaying_magnetic_sine_wave_initial_conditions function in the integrator_main.cpp
    resistivity = 10.0
    kx = 2 * np.pi / physical_grid_width  
    ky = 2 * np.pi / physical_grid_height
    
    return by_amplitude * np.sin(kx * x_coordinate) * np.sin(ky * y_coordinate) * np.exp(- resistivity * (kx * kx + ky * ky) * current_time)


target_sim_time = 0.015625 # seconds (simulation time which log-log plot will pick data from) NOTE: must be an exact interger multiple of largest time interval * snapshot frequency, data from each run will not be taken from the exact same time, so plot will be incorrect

script_dir = Path(__file__).parent
output_dir = script_dir.parent / "plot_data" 
directories = [ # more directories can be added if made, empty directories will be skipped
    str(output_dir / "timestep1/snapshot_*.dat"),
    str(output_dir / "timestep2/snapshot_*.dat"),
    str(output_dir / "timestep3/snapshot_*.dat"),
    str(output_dir / "timestep4/snapshot_*.dat"),
    str(output_dir / "timestep5/snapshot_*.dat"),
    str(output_dir / "timestep6/snapshot_*.dat"),
    str(output_dir / "timestep7/snapshot_*.dat")
]

error_data = []
runs = []

for folder in directories:

    snapshots = sorted(glob.glob(folder))

    if not snapshots:

        print(f"Skipping empty or missing directory: {folder}")

        continue

    header_data = np.fromfile(snapshots[0], dtype=np.float64, count=10)
    current_timestep = header_data[9]
    x_node_count = int(header_data[0])
    y_node_count = int(header_data[1])
    ghost_cell_count = int(header_data[2])
    shape_data = [
        x_node_count + 2 * ghost_cell_count,
        y_node_count + 2 * ghost_cell_count,
        ghost_cell_count,
    ]

    best_file = None
    best_time_diff = float("inf")
    chosen_actual_time = 0.0

    for snapshot_path in snapshots:
        t_frame = np.fromfile(snapshot_path, dtype=np.float64, count=10)[6]
        difference = abs(t_frame - target_sim_time)
        if difference < best_time_diff:
            best_time_diff = difference
            best_file = snapshot_path
            chosen_actual_time = t_frame

    current_timestep_data = np.fromfile(best_file, dtype=np.float64)
    current_by_data = prepare_snapshot_data(current_timestep_data, shape_data)["by_2D"]
    runs.append((current_timestep, current_by_data, chosen_actual_time))

# sort from largest dt to smallest dt so we can use the smallest timestep run as reference
runs.sort(key=lambda r: r[0], reverse=True)
ref_dt, ref_by, ref_time = runs[-1]
print(f"Reference run: dt = {ref_dt:.7f} s at t_actual = {ref_time:.6f} s")

timestep_data = []
error_data = []

for dt, by_data, t_actual in runs[:-1]:
    # check that all runs matched the same timestamp
    if abs(t_actual - ref_time) > 1e-9:
        print(f"WARNING: dt={dt} sampled at t={t_actual:.6f}s vs ref t={ref_time:.6f}s")

    rms_error = np.sqrt(np.mean((by_data - ref_by) ** 2))
    timestep_data.append(dt)
    error_data.append(rms_error)
    print(f"dt: {dt:.7f} s | RMS Error: {rms_error:.8e} | t_actual: {t_actual:.6f} s")

slope, intercept = np.polyfit(np.log10(timestep_data), np.log10(error_data), 1)
log_dt_min = np.log10(np.min(timestep_data))
log_dt_max = np.log10(np.max(timestep_data))

x_data_log = np.linspace(log_dt_min, log_dt_max, 1000)
y_data_log = slope * x_data_log + intercept

line_bf_x = 10 ** x_data_log
line_bf_y = 10 ** y_data_log

fig = plt.figure(figsize = (10, 6))
ax = fig.add_subplot()
ax.set_title("Log-Log Plot of Temporal RMS Error in $B_y$ for a Decaying Magnetic Sine Wave")
ax.set_ylabel("Temporal RMS Error / dimensionless")
ax.set_xlabel("Timestep / s")
fit_label = rf'Line of Best Fit: $E = {10 ** intercept:.2f} \cdot (\Delta t)^{{{slope:.2f}}}$ (Slope $p = {slope:.5f}$)'
plt.loglog(timestep_data, error_data, 'ro', markersize = 4)
plt.loglog(line_bf_x, line_bf_y, 'b--', label = fit_label)
plt.grid(True, which = "both", linestyle = ":", alpha = 0.7)
plt.tight_layout()
plt.legend()

plt.savefig(
    'temporal_error_plot.png',
    dpi = 300,                  
    bbox_inches = 'tight',      
    pad_inches = 0.05,          
    transparent = False,        
    facecolor = 'white'
)

plt.show()
