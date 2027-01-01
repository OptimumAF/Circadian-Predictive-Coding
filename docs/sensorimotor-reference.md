# Delayed-cue sensorimotor reference

This is the functional numerical fidelity tier for the sensorimotor roadmap.
One signed instruction identifies a goal at the first tick. Later ticks carry
position and observed displacement. The simulator goal stays private. Passive
delay ticks update the circuit without moving the environment. Each episode
starts with zero recurrent state.

The fixed circuit has three tanh sensory signals, eight tanh integrators,
four tanh command units and one fitted motor score. All arms share sensory
and command wiring and the ridge readout procedure. The structured and
degree-matched rewired recurrent matrices each have sixteen active edges.
The dense comparator has 64, and the memoryless comparator has zero.
The implementation stores dense arrays even when wiring is sparse.

```powershell
python -m scripts.run_line_dynamics_demo --sensorimotor --describe
python -m scripts.run_line_dynamics_demo --sensorimotor --output sensorimotor.json
```

| Circuit | Development goals reached | Real steps | TRAIN score MSE |
| --- | ---: | ---: | ---: |
| Structured sparse | 6 / 8 | 26 | 0.0454 |
| Degree-matched rewired | 8 / 8 | 16 | 0.0343 |
| Dense recurrence | 4 / 8 | 36 | 0.2644 |
| Memoryless | 4 / 8 | 28 | 0.5001 |

The rewired configuration performed best for this seed and these delays.
The result is a local closed-loop test of fixed dynamics with a trained
readout. Biological circuit fidelity, package-level NCP comparison,
multi-seed robustness and sparse scaling remain separate work.

The layer names follow the reference sensorimotor abstraction. The discrete
tanh transitions and fixed wiring here are different from the published
continuous-time neuron model. [Lechner et al., Neural Circuit Policies enabling auditable autonomy](https://www.nature.com/articles/s42256-020-00237-3).

## Official LTC NCP comparison

The optional mode uses ncps 1.0.1 and CPU Torch. See the
[release file comparison](reports/ncp-reference-sources.md) for source identity limits.
The official package wheel
SHA-256 is 249b2a62c38608df62d454fe20f4e880f74c27ef97ea3a45e101d47b1b273fb5.
It uses four integration units, four command units, four native motor outputs,
the default six LTC solver unfolds and one unit of elapsed time per observation.

```powershell
python -m scripts.run_line_dynamics_demo --official-ncp --describe
python -m scripts.run_line_dynamics_demo --official-ncp --output official-ncp.json
```

The same 12 TRAIN labels fit five motor coefficients on the frozen native
outputs. The official reference solved four of eight development cases in 32
real steps. Its native model used 950 frozen parameters, 20 internal edges
and seven sensory edges. The previous structured 6/8 and rewired 8/8 results
remain the comparison for this split. The LTC solver and its topology change
together, so the differences do not isolate a topology effect.
