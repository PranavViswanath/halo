"""NKI 0.8 toolchain probes, CPU only: simulator correctness, CPU compile, compiler-predicted latency.

Run inside the Halo image with trainium_rl/probe/in_image_check.sh. Measured 2026-12-03 on WSL CPU:
1024^3 fp32 matmul predicts 551,888 ns (tiles reloaded) vs 172,350 ns (loads hoisted) on trn2, deterministic;
a kernel overflowing SBUF passes nki.simulate and fails compile_to_bir. The compiler modules are internal: pin nki.
"""
