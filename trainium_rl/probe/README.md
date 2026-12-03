# NKI probes (run 3 Dec 2026, WSL Ubuntu 24.04, Python 3.12, CPU only, no Trainium)

    python3 -m venv venv && ./venv/bin/pip install --extra-index-url https://pip.repos.neuron.amazonaws.com "nki==0.8.0" numpy
    NEURON_LOGICAL_NC_CONFIG=1 ./venv/bin/python p1_simulate_and_predict.py
    NEURON_LOGICAL_NC_CONFIG=1 ./venv/bin/python p2_matmul_naive_vs_hoist.py
    NEURON_LOGICAL_NC_CONFIG=1 ./venv/bin/python p3_determinism_dtype.py

Observed:
- p1: 128x512 add simulates correctly (0.41 s); compile_to_bir(emit_predicted_latency=True) returns total_time_ns
  6860 (trn2) / 6721 (trn1) plus per-engine estimated_utilization and SBUF/PSUM scratch sizes. No device, no neuronx-cc.
- p2: 1024^3 fp32 matmul. naive (reload tiles inside K loop) 551,888 ns trn2 / 408,784 ns trn1;
  hoisted 172,350 ns trn2 / 86,656 ns trn1. Tensor util 23.6% -> 65.5% (trn2). Both simulate correct (rel err 2e-7).
  A kernel that allocates 480 KB/partition SBUF PASSES the simulator but the compile FAILS with
  "Out of memory in sbuf ... capacity 212984 bytes/partition".
- p3: predictions identical across 3 runs; bf16 hoisted 107,904 ns (19.9 TFLOPS predicted, ~25% of the 79 TF
  NeuronCore-v3 bf16 peak) vs fp32 hoisted 172,350 ns.
Caveat: nki.compiler.driver / ncc_driver are marked INTERNAL ("may change without notice"); pin nki==0.8.0.
Fidelity of the predictor against real Trn2 timing is NOT yet measured.
