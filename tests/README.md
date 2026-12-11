# tests/

Run the automated test suite from the project root with:

```bash
pytest
```

The tests cover:

- **Operators:** dimensions, adjoint and number-operator relations, commutation relation, Hermiticity, parity unitarity, and the action of the annihilation operator.
- **States:** normalization and parity of coherent and cat states, and cat-state population near the Fock-space cutoff.
- **MCWF trajectories:** state normalization during trajectories with quantum jumps and the expected parity change after photon-loss events.
- **MCWF ensemble:** comparison of mean photon number and parity with the Lindblad solution for photon loss, plus trace and Hermiticity checks for the ensemble-averaged density matrix.
