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
