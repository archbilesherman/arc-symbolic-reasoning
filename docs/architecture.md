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

## V7: Persistent Failure-Guided Reasoning

V7 retains the V6c symbolic language and primitive vocabulary,
but replaces one-shot synthesis with an optional sequential
reasoning process.

### Reasoning Components

| Component | Responsibility |
|---|---|
| `failure_evidence.py` | Characterize execution and prediction failures |
| `revision_memory.py` | Retain useful unsuccessful hypotheses and their evidence |
| `revision.py` | Construct evidence-guided structural modifications |
| `sequential.py` | Coordinate sequential observation, verification, revision, and search budgets |

### Reasoning Cycle

1. Observe the next input-output demonstration.
2. Reevaluate surviving hypotheses.
3. Remove contradicted hypotheses from the active version space.
4. Preserve useful failed hypotheses in revision memory.
5. Generate ordinary and revised candidate hypotheses.
6. Verify candidates against every observed demonstration.
7. Update the active version space and failure memory.

The active version space contains only exactly consistent
hypotheses. Revision memory contains unsuccessful hypotheses
that may provide useful information for subsequent reasoning.

### Failure Evidence

V7 distinguishes output shape mismatches, pixel discrepancies,
and primitive applicability failures. This information provides
heuristic guidance for prioritizing structural modifications.

Failure characterization does not establish the causal source
of every incorrect prediction. Proposed revisions remain
subject to exact consistency verification.

### Computational Bounds

All complete candidate proposals share one task-level budget.
Unused proposal capacity is carried into later demonstrations.

Intermediate expression evaluations, retained-hypothesis
rechecks, memory refresh evaluations, and cached outcomes are
recorded separately.

Revision memory is bounded and task-local. An evaluation cache
is shared across V7 controls for computational efficiency,
but cached failures are not used for revision unless admitted
to revision memory.

### Experimental Controls

V7 provides sequential, unguided, contradiction-driven,
partial-refinement, full, and stateless configurations.

These configurations isolate sequential observation, structural
revision, evidence-guided candidate prioritization, and
persistent failure memory without introducing additional
symbolic primitives.

### V7b: Revision-First Recovery

V7a prioritizes ordinary synthesis before structural revision, including when new evidence exhausts the active version space.

V7b introduces an optional revision-first scheduling policy. When all previously surviving hypotheses become inconsistent and eligible failure knowledge is available, the agent attempts structural revision before ordinary synthesis.

The revision operators, primitive vocabulary, memory capacity, hypothesis ranking, and total candidate budget remain unchanged.

The `v7_revision_first_800` configuration is derived directly from `v7_partial_800`, allowing the scheduling policy to be evaluated independently of other architectural changes.

Recovery attribution alone does not establish that revision is superior to ordinary synthesis. Evaluation must additionally consider recovery frequency, computational efficiency, final hypothesis coverage, and held-out prediction accuracy.

### V7c: Failure-Constrained Revision

V7c derives necessary conditions for successful structural substitution from observed failure evidence and primitive semantics. 

Applicability constraints eliminate substitutions that cannot resolve localized execution failures. Dimensional constraints eliminate substitutions incompatible with the required output dimensions under the unchanged surrounding operation.

Constraints are evaluated before complete hypothesis execution. All surviving proposals must still satisfy every observed demonstration.

The v7_constrained_800 configuration extends V7a Partial, preserving its primitive vocabulary, memory policy, scheduling, and task-level candidate budget.

Constraint checks and intermediate executions are recorded separately. Equal complete-candidate budgets do not imply equal computational expenditure.

Adaptive resource allocation and persistent constraint memory remain directions for future work.