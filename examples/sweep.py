from cryo_coax import CoaxGeometry, StageSegment, simulate_cryo_line

# Example: compare CuNi upper stages + 10/20/30 dB attenuation at 6 GHz
custom_line = [
    StageSegment("50K Stage",    300.0, 50.0,  0.25, "CuNi",  cold_stage_atten_db=0.0),
    StageSegment("4K Stage",      50.0,  4.0,  0.25, "CuNi",  cold_stage_atten_db=10.0),
    StageSegment("Still (0.8K)",   4.0,  0.8,  0.20, "SS304", cold_stage_atten_db=0.0),
    StageSegment("CP (0.1K)",      0.8,  0.1,  0.15, "SS304", cold_stage_atten_db=20.0),
    StageSegment("MXC (10mK)",     0.1,  0.01, 0.15, "NbTi",  cold_stage_atten_db=30.0),
]

results = simulate_cryo_line(custom_line, p_rf_in_w=2e-3, freq_hz=6.0e9, n_nodes=121)
for s in results:
    print(f"{s.stage_name:<14} Load={s.total_cold_stage_load_w*1e6:8.2f} uW | n_th={s.n_photons_after_stage:.3e}")