# Simulating Decoherence of Schrödinger Cat States via the Quantum Monte Carlo Wavefunction

**Numerical Physics Project**  
Anna Iranzo · Andriana Misailidi

## About the project

We simulate the decoherence of Schrödinger cat states in a single bosonic
cavity mode under **photon loss** and **pure dephasing**, using the
Monte Carlo Wavefunction (MCWF) method and comparing it to the exact Lindblad master equation.

## Our numerical methods
We implemented the **Monte Carlo Wavefunction (MCWF) method** ourselves. Our code propagates individual quantum trajectories, samples stochastic quantum jumps, and averages over trajectories to estimate the density matrix and observables.

For comparison, we also implemented a **fourth-order Runge–Kutta solver for the Lindblad master equation**. We use it as a reference to examine the accuracy and convergence of the MCWF simulations.

QuTiP is used for quantum-state representation in some parts of the project; the MCWF and Lindblad solvers are implemented in this repository.

## Repository structre

| Path | Contents |
|---|---|
| [`src/`](src/) | Simulation code: MCWF, Lindblad evolution, Schrödinger evolution, operators, cat states, plotting, and configuration |
| [`scripts/`](scripts/) | Scripts used to generate figures and run analyses |
| [`results/figures/`](results/figures/) | Generated plots and visualisations |
| [`notebooks/`](notebooks/) | Exploratory Jupyter notebooks |
| [`tests/`](tests/) | Automated tests for the implementation |
| [`report/`](report/) | LaTeX source for the report |
| [`slides/`](slides/) | Presentation source files |
| [`docs/`](docs/) | Project notes and documentation |
| [`references/`](references/) | Bibliography |

## Installation

The project uses Python 3.11 and the dependencies listed in [`environment.yml`](environment.yml). Create and activate the Conda environment from the repository root:

```bash
conda env create -f environment.yml
conda activate mcwf-cat
```

## Running the project
The scripts are designed to be run from the repository root. To run the combined workflow:

```bash
python python src/run_scripts.py  
```

Individual analyses can also be run seperately. For instance: 

```bash
python scripts/fig03_mcwf_decoherence.py
```

## Running the tests

From the repository root:

```bash
pytest
```


