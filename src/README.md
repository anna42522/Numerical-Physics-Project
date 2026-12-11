# `src/`

This directory contains the project's reusable numerical and plotting code.

| File | Contents |
|---|---|
| `cat_states.py` | Coherent and Schrödinger cat state construction, collapse operators, and truncation checks |
| `operators.py` | Fock-space operators and collapse-operator helpers |
| `hamiltonian.py` | Free and effective Hamiltonian construction |
| `schrodinger.py` | Schrödinger-equation evolution helpers |
| `lindblad.py` | Lindblad master-equation evolution using RK4 |
| `mcwf.py` | MCWF trajectories and ensemble averages |
| `config.py` | Loading `config.yaml` and constructing the simulation time grid |
| `plotting.py` | Plotting helpers, including Wigner functions |
| `plot_style.py` | Shared plot colors and style settings |
| `compare_mcwf_lindblad.py` | MCWF and Lindblad comparison utilities |
| `run_scripts.py` | Entry points for running project figure workflows |

Simulation parameters, including the Fock-space cutoff `N_cut`, are defined in the project-root `config.yaml` and loaded through `config.py`.
