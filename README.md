# Ghostbusters — Probabilistic Inference

Tracking agents you cannot observe directly, using only noisy distance readings.
Course project (UC Berkeley CS 188, project 4).

The problem is a hidden Markov model: the ghost's position is the hidden state,
the noisy distance reading is the evidence, and the ghost's movement is the
transition model. Each timestep runs two updates.

- **Observation update** — multiply the belief by the observation likelihood and
  renormalize. This is Bayes' rule applied to the current belief.
- **Time elapse** — push the belief forward through the transition model.

## What's implemented

`inference.py`

- `DiscreteDistribution` — a belief over states, with `normalize`, `sample` and `argMax`.
- `ExactInference` — the forward algorithm. Maintains an exact belief over every
  legal position. Correct, but linear in the size of the state space on every update,
  which stops being affordable once several ghosts are tracked jointly, since the
  joint space grows multiplicatively.
- `ParticleFilter` — the same filtering problem by sequential Monte Carlo. A fixed
  budget of weighted samples approximates the belief, with resampling on observation
  and forward simulation on time elapse. Trades exactness for a cost that does not
  grow with the state space.

`factorOperations.py`

- `joinFactors` and `eliminate` — the two primitives of Bayes net inference.
- `inferenceByVariableElimination` — pushes sums inside products and reuses
  intermediate factors, instead of enumerating the full joint. Cost depends on the
  elimination order rather than on the raw number of variables.

## Notes

Exact inference and the particle filter solve the same problem and are worth
comparing directly: the particle filter's error comes from sampling, and its
characteristic failure is particle deprivation, where every sample receives zero
weight and the belief has no mass left to resample from.

## Stack

Python. The Pacman simulation harness is course-provided; the inference code is mine.
