# scripts/

This directory contains scripts for generating figures and running numerical analyses. Run them from the project root; generated figures are saved in `results/figures/`.

```bash
python scripts/fig01_cat_wigner.py
```

| Script | Figure |
|---|---|
| `fig01_cat_wigner.py` | Cat-state Wigner functions and evolution under photon loss and dephasing |
| `fig02_lindblad_decoherence.py` | Lindblad decoherence of an even Schrödinger cat state |
| `fig03_mcwf_decoherence.py` | MCWF decoherence of an even Schrödinger cat state |
| `fig04_alpha_scaling.py` | Parity-collapse dynamics and decoherence-time scaling with cat amplitude |
| `fig05_mcwf_decoherence_seed_dependence.py` | MCWF decoherence for different random seeds |
| `fig06_mcwf_decoherence_Ntraj_dependence.py` | MCWF decoherence versus the number of trajectories |
| `fig07_mcwf_advantages.py` | MCWF quantum-jump dynamics, memory use, and runtime comparison |
| `fig08_macroscopic_cat_benchmark.py` | Decoherence benchmark for a macroscopic Schrödinger cat state |

Naming: `figNN_short_description.py`.
