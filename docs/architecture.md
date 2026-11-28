# ARC Symbolic Reasoning Architecture

## 1. Project Overview

This project investigates knowledge-based artificial intelligence techniques
for hypothesis generation, verification, and revision within the Abstraction
and Reasoning Corpus (ARC).

The primary research objective is to investigate how symbolic hypotheses can
be represented, maintained, and generalized across successive input-output
demonstrations.

The project is not primarily intended to produce a competitive end-to-end
ARC solver. ARC serves as an experimental environment for investigating
symbolic reasoning and hypothesis revision.

## 2. Research Objectives

The system investigates the following reasoning capabilities:

- Symbolic knowledge representation.
- Generate-and-test reasoning.
- Version-space learning.
- Concept learning.
- Compositional hypothesis generation.
- Counterexample-driven hypothesis revision.
- Cross-demonstration generalization.

An important distinction is maintained between representational capability
and reasoning capability.

Representational capability describes what hypotheses the system is capable
of expressing.

Reasoning capability describes whether the system can automatically discover
and maintain those hypotheses given observed evidence.

## 3. Architectural Evolution

| Version | Primary Contribution |
|---|---|
| V1 | Pixel-level hypothesis generation and verification |
| V2 | Object-based representations |
| V3 | Relational reasoning and object transformations |
| V4 | Concept learning, diagnostic evidence, and revision mechanisms |
| V5 | Multicolor representations and compositional reasoning |
| V6 | Typed, compositional symbolic expression language (in development) |

Version boundaries identify major architectural contributions rather than
implying that every component was introduced exclusively within one version.

Future versions may investigate structural hypothesis revision, hypothesis
complexity, ranking, and search efficiency independently.

## 4. Motivation for V6

The V5 diagnostic experiments identified substantial limitations in the
existing hypothesis representation.

### 4.1 Diagnostic Results

| Metric | V5 Result |
|---|---:|
| Task accuracy | 26/400 (6.50%) |
| Sequential hypothesis coverage | 28/400 (7.00%) |
| Independent demonstration satisfiability | 191/1302 (14.67%) |
| Tasks without an independent explanation | 333/400 (83.25%) |

The diagnostic framework consists of four completed investigations:

- D1: Version-space profiling.
- D2: Independent demonstration satisfiability.
- D3: Search-budget sensitivity.
- D4: Representation and mechanism ablation.

These diagnostics indicate that:

- Most demonstrations cannot be explained by discovered V5 hypotheses.
- Increasing search budgets by up to 8x did not improve coverage on the
  selected diagnostic subset.
- Object representations and compositional reasoning substantially improve
  explanatory coverage.
- Existing transformation parameters may be too restrictive to generalize
  across demonstrations.
- Expanded conceptual vocabulary contributes coverage improvements that
  are not uniquely attributable to counterexample-driven revision.

These results motivate increasing the expressive power of the hypothesis
language before substantially redesigning search and revision mechanisms.

The diagnostic results do not establish exhaustive unsatisfiability within
the existing language. Unexplored search strategies may still discover
additional hypotheses.

## 5. Architectural Layers

The V6 architecture separates the system into five conceptual layers.

### 5.1 Representation Layer

Responsible for extracting and representing information contained within
ARC grids.

Existing capabilities include:

- Raw pixel grids.
- Monochromatic connected components.
- Multicolor connected components.
- Object attributes.
- Spatial relationships.
- Geometric properties.

Proposed extensions include:

- First-class spatial regions.
- Object collections and groups.
- Positions and displacement vectors.
- Composable spatial abstractions.

The representation layer should expose reusable information without
determining which hypotheses are appropriate for a task.

### 5.2 Symbolic Language Layer

Responsible for representing executable computations over symbolic values.

The language supports the construction of hypotheses from reusable
expressions rather than exclusively from predefined operator classes.

Its responsibilities include:

- Symbolic type definitions.
- Immutable expression structures.
- Literal values and variable references.
- Primitive registration.
- Static type validation.
- Recursive expression evaluation.

The symbolic language should remain independent of ARC hypothesis search
strategies.

### 5.3 Primitive Layer

Responsible for connecting symbolic expressions to concrete computational
implementations.

Examples include:

- Object extraction.
- Attribute access.
- Logical comparisons.
- Arithmetic.
- Collection operations.
- Spatial operations.
- Grid and object transformations.

A primitive defines a reusable computation, its accepted input types,
and its return type.

Whenever practical, primitives should reuse existing representation and
transformation implementations.

### 5.4 Synthesis Layer

Responsible for constructing candidate symbolic programs.

Planned synthesis mechanisms include:

- Type-directed expression generation.
- Evidence-directed generation.
- Bounded expression depth.
- Candidate deduplication.
- Controlled composition of primitives.

The synthesis layer determines which expressions to construct. It does not
implement their execution semantics.

### 5.5 Reasoning Layer

Responsible for evaluating and maintaining hypotheses across demonstrations.

Existing responsibilities include:

- Generate-and-test reasoning.
- Version-space filtering.
- Candidate verification.
- Failure analysis.
- Revision memory.
- Hypothesis revision.
- Prediction.

V6 will preserve the existing reasoning principles while introducing
compatibility with expression-based hypotheses.

Substantial redesign of structural revision and hypothesis ranking is
outside the initial V6 scope.

## 6. System Data Flow

The intended V6 reasoning pipeline is:

    ARC Input-Output Demonstrations
                  |
                  v
          Representation Layer
                  |
                  v
        Symbolic Primitive Library
                  |
                  v
          Hypothesis Synthesis
                  |
                  v
       Expression Type Validation
                  |
                  v
          Symbolic Interpreter
                  |
                  v
       Generate-and-Test Verification
                  |
                  v
              Version Space
                  |
                  v
               Prediction

Failure analysis and hypothesis revision interact with the reasoning
pipeline when candidate hypotheses become inconsistent with observations.

During early V6 development, the language and interpreter will be tested
independently of automatic synthesis and revision.

## 7. Existing Module Responsibilities

### 7.1 Representation

| Module | Responsibility |
|---|---|
| `pixels.py` | Pixel-level grid transformations |
| `objects.py` | Connected-component extraction and object properties |
| `multicolor.py` | Multicolor object representations |
| `relations.py` | Spatial and attribute relationships |
| `selectors.py` | Constraint-based object selection |
| `concepts.py` | Executable concepts represented by symbolic literals |

### 7.2 Programs and Hypotheses

| Module | Responsibility |
|---|---|
| `operators.py` | Object-level transformation execution |
| `programs.py` | Composite program representation |
| `hypotheses.py` | Candidate hypothesis representation and complexity |
| `generator.py` | Initial candidate hypothesis generation |
| `composition.py` | Compositional hypothesis generation |

### 7.3 Reasoning and Learning

| Module | Responsibility |
|---|---|
| `concept_learner.py` | Concept induction from demonstrations |
| `failure_analysis.py` | Diagnostic analysis of inconsistent hypotheses |
| `revision_memory.py` | Persistent information about rejected hypotheses |
| `hypothesis_revision.py` | Counterexample-driven candidate revision |
| `solver.py` | Reasoning orchestration and prediction |

### 7.4 Evaluation

| Module | Responsibility |
|---|---|
| `evaluate.py` | Dataset-level experimental evaluation |
| `diagnostics/` | Architectural diagnostic experiments |
| `tests/` | Unit, integration, and regression testing |

## 8. V6 Symbolic Package

The initial symbolic language implementation will reside in:

    src/arc_symbolic/symbolic/
        __init__.py
        types.py
        expressions.py
        context.py
        registry.py
        validation.py
        interpreter.py

### 8.1 Module Responsibilities

| Module | Responsibility |
|---|---|
| `types.py` | Symbolic value categories and type compatibility |
| `expressions.py` | Immutable abstract syntax tree structures |
| `context.py` | Runtime inputs and variable bindings |
| `registry.py` | Primitive signatures and execution implementations |
| `validation.py` | Static expression validation |
| `interpreter.py` | Recursive expression execution |
| `__init__.py` | Public symbolic package interface |

### 8.2 Dependency Principles

The symbolic package should follow these dependency principles:

- Type definitions should not depend on expression execution.
- Expression structures should not depend on the interpreter.
- Expression structures should not implement ARC-specific transformations.
- The registry should define primitive interfaces independently of synthesis.
- Validation should inspect expressions without executing their primitives.
- The interpreter should execute validated expressions using registered
  primitives and an execution context.
- ARC-specific primitives should reuse existing representation modules.
- Existing representation modules should not depend on the symbolic package.
- The symbolic package should not depend on the legacy hypothesis generator
  or solver.

These constraints are intended to minimize circular dependencies and
maintain independently testable components.

## 9. Interaction with Existing Architecture

The V6 architecture follows an incremental migration strategy.

Existing representation algorithms remain valuable computational
foundations for the new symbolic language.

For example, the existing object representation exposes an area property.
The symbolic language can register an `area` primitive that accesses this
property without reimplementing object geometry.

Similarly, predefined relationships can be expressed through compositions
of more general primitives.

The existing `same_size` relationship can be represented conceptually as:

    Equal(Area(object_a), Area(object_b))

This enables additional relationships such as:

    GreaterThan(Area(object_a), Area(object_b))

    Equal(Area(object_a), Multiply(2, Area(object_b)))

The underlying representation remains unchanged while the expressive
capabilities of the hypothesis language increase.

Existing V5 operator-based and expression-based hypotheses should coexist
during V6 development.

This preserves experimental baselines and allows independent evaluation
of the new symbolic architecture.

## 10. Knowledge, Expressions, and Hypotheses

The architecture distinguishes between three related concepts.

### Knowledge

Information extracted or computed from an input.

Example:

    An object contains eight occupied cells.

### Expression

An executable symbolic computation over represented knowledge.

Example:

    Multiply(2, Area(reference_object))

### Hypothesis

A proposed executable explanation for the relationship between an input
and its corresponding output.

Example:

    Recolor(
        largest_object,
        ColorOf(smallest_object)
    )

A hypothesis can contain multiple expressions that compute intermediate
values required to produce an output.

A valid ARC hypothesis must ultimately produce a grid.

## 11. Hypothesis Verification

The system evaluates hypotheses against observed input-output pairs.

Given a hypothesis set H and a demonstration (x, y), the consistent version
space is defined as:

    V = {h in H : h(x) = y}

For successive demonstrations, existing hypotheses are retained only when
they remain consistent with all observed evidence.

When new hypotheses are introduced through generation or revision, they
must be verified against previously observed demonstrations before being
admitted to the consistent version space.

V6 changes how hypotheses are represented and generated, but preserves
exact input-output consistency as the verification criterion.

## 12. Hypothesis Complexity

The existing V5 complexity function assigns heuristic costs to different
operator families and constraints.

These costs influence hypothesis ordering and candidate selection.

The complexity function is not a learned probability model, execution
cost estimate, or measure of prediction error.

A substantial redesign of hypothesis complexity is deferred to a later
version.

V6 may require a provisional complexity value for compatibility with
existing hypothesis interfaces. Such a value should be documented and
should not modify the scoring of existing V5 hypotheses.

## 13. V6 Development Roadmap

- [ ] 6.1: Typed symbolic language foundation.
- [ ] 6.2: Scene and spatial abstractions.
- [ ] 6.3: Composable predicates and selection.
- [ ] 6.4: Dynamic transformations and intermediate values.
- [ ] 6.5: Representational validation.
- [ ] 6.6: Automatic symbolic hypothesis synthesis.
- [ ] 6.7: Solver integration and experimental evaluation.

Each stage should introduce independently testable functionality before
subsequent stages depend on it.

## 14. Evaluation Strategy

V6 evaluation should distinguish three levels of architectural success.

### Representational Success

The symbolic language can express transformations that are unavailable
within the existing operator-centric language.

This can be evaluated using manually constructed programs and controlled
synthetic demonstrations.

### Reasoning Success

The synthesis mechanism can automatically discover expressive hypotheses
from observed demonstrations.

This can be evaluated using hypothesis coverage and demonstration
satisfiability.

### Generalization Success

Automatically discovered hypotheses correctly predict previously unseen
outputs.

This can be evaluated using held-out ARC inputs and appropriately separated
development and evaluation tasks.

Relevant experimental measurements include:

- Independent demonstration satisfiability.
- Sequential hypothesis coverage.
- Task prediction accuracy.
- Conditional accuracy among covered tasks.
- Hypothesis evaluations.
- Runtime.
- Failure categories.

V5 should remain available as a regression baseline.

## 15. Architectural Principles

Development should prioritize:

1. Generalizable primitives over task-specific operators.
2. Compositional expressions over fixed transformation attributes.
3. Explicit symbolic types over implicit value compatibility.
4. Reusable knowledge representations.
5. Deterministic and inspectable execution.
6. Controlled and reproducible hypothesis generation.
7. Exact consistency verification.
8. Independently testable architectural components.
9. Experimental isolation of major architectural changes.
10. Backward compatibility with established evaluation baselines.

The objective is not to eliminate predefined knowledge.

The objective is to make existing and newly introduced knowledge
composable, executable, and available to general-purpose symbolic
reasoning mechanisms.