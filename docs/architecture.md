# ARC Symbolic Reasoning Architecture

## Research Objective

This project investigates hypothesis generation, maintenance, and revision in the Abstraction and Reasoning Corpus (ARC) through knowledge-based AI.

Experiments across V1–V5 demonstrated the potential of hypothesis revision but identified representational expressiveness as a significant limitation. V6 replaces the previous collection of specialized hypothesis representations with a unified, typed symbolic expression language.

## Architecture

| Component | Responsibility |
|---|---|
| `src/objects.py` | Monochromatic object representation and extraction |
| `src/multicolor.py` | Multicolor object representation and extraction |
| `src/pixels.py` | Fundamental grid transformations |
| `src/primitives/` | Executable symbolic operations |
| `src/symbolic/` | Expression representation, validation, interpretation, and synthesis |
| `src/hypotheses.py` | Executable hypotheses and structural complexity |
| `src/solver.py` | Hypothesis verification and prediction |
| `src/evaluate.py` | Experimental evaluation and reporting |
| `tests/` | Unit, representational, and integration testing |

## Reasoning Pipeline

1. Observe input-output demonstrations.
2. Extract evidence about grid dimensions, colors, regions, and transformations.
3. Generate typed symbolic expressions through bounded, evidence-guided synthesis.
4. Retain expressions that exactly reproduce every observed demonstration.
5. Rank surviving hypotheses using structural complexity and deterministic ordering.
6. Execute surviving hypotheses on unseen inputs.

The solver returns up to two distinct valid predictions. If no applicable hypothesis produces a valid prediction, the input grid is returned as a fallback.

## Architectural Principles

- A unified representation for executable hypotheses.
- Compositional reasoning through reusable symbolic primitives.
- Explicit type checking and variable scoping.
- Exact consistency across observed demonstrations.
- Bounded, deterministic hypothesis synthesis.
- Separation of representation, execution, synthesis, and evaluation.

## Current Baseline

The consolidated V6 architecture achieves the following results on the 400 ARC-AGI-1 training tasks.

| Metric | Result |
|---|---:|
| Tasks solved | 36/400 (9.00%) |
| Consistent hypothesis coverage | 37/400 (9.25%) |
| Symbolic candidates evaluated | 67,161 |
| Intermediate evaluations | 287,467 |
| Observed wall runtime (10 workers) | 174.571 seconds |

Architectural consolidation preserved the measured symbolic search workload and aggregate predictive performance.

## Current Limitations

The synthesis engine searches a bounded, predefined grammar rather than the entire space of valid symbolic expressions.

Synthesis currently operates over all observed demonstrations simultaneously. Persistent symbolic hypothesis revision, counterexample-driven structural refinement, and expanded representational capacity remain research objectives.