"""Post-training gpt-oss-20b with Halo to write AWS Trainium (NKI) kernels; separate from Halo, Apache-2.0.

Layout: probe/ toolchain checks, tasks/ seeded generator, grader/ gates G0-G4, environment/ Halo environment,
data/ teacher trajectories, eval/ the eval command, recipes/ Halo configs, modal/ launchers.
Pinned toolchain: nki==0.8.0 from https://pip.repos.neuron.amazonaws.com (PyPI's nki is a placeholder).
"""
