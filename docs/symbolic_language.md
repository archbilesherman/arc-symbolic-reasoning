# Symbolic Expression Language

## Overview

The symbolic language represents ARC hypotheses as immutable, typed expression trees. Transformations, object selection, relational predicates, and dynamically computed parameters can be composed into executable programs.

Unlike the previous architecture, a hypothesis is not restricted to a predefined transformation class or fixed-length sequence of operators.

## Type System

| Category | Types |
|---|---|
| Scalar | Boolean, Integer, Color |
| Spatial | Position, Vector, Cell, Region |
| Grid | Grid |
| Object | Object, MultiColorObject |
| Collection | ObjectSet, MultiColorObjectSet |
| Grouped collection | ObjectGroups, MultiColorObjectGroups |

Type compatibility is exact. Implicit conversions and subtyping are not supported.

## Expression Model

Expressions are represented using four abstract syntax tree node types.

| Expression | Purpose |
|---|---|
| `Literal` | Typed constant value |
| `Variable` | Reference to a scoped runtime binding |
| `Call` | Invocation of a registered primitive |
| `CollectionQuery` | Evaluation of a scoped expression over a collection |

Collection queries support filtering, maximization, minimization, and grouping. Nested queries enable relational predicates between objects.

## Primitive Families

| Family | Responsibility |
|---|---|
| Entities | Extract objects, cells, and regions |
| Attributes | Compute object and grid properties |
| Arithmetic | Compute numerical parameters |
| Logic | Evaluate predicates and comparisons |
| Collections | Count, select, and combine represented entities |
| Colors | Analyze color distributions and frequencies |
| Spatial | Construct, compare, and manipulate regions and coordinates |
| Transformations | Produce modified or newly constructed grids |

Primitives declare their argument types, return type, and execution implementation through the primitive registry.

## Composition

An expression can consume the result of another expression, allowing transformation parameters to be computed from the input rather than fixed during hypothesis construction.

**Foreground cropping**

`crop_region(grid, foreground_region(grid))`

**Dynamic scaling**

`scale_grid(grid, region_area(foreground_region(grid)), region_area(foreground_region(grid)))`

**Largest-object selection**

`argmax(objects(grid, 4), obj -> area(obj))`

These examples use simplified notation for the underlying typed expression trees.

## Execution Semantics

Expressions are statically validated before execution. The interpreter recursively evaluates expressions within an execution context containing the input grid and any locally scoped variables.

Invalid types, unbound variables, and incorrect primitive signatures are rejected during validation. Expressions that cannot be applied to a particular input may fail during execution.

An executable symbolic hypothesis must produce a valid ARC grid.

## Hypothesis Synthesis

The synthesis engine constructs candidate expressions using bounded, evidence-guided grammar rules.

Candidates are structurally deduplicated and evaluated against every observed demonstration. Only exactly consistent expressions enter the final version space.

Default search bounds:

| Parameter | Value |
|---|---:|
| Maximum candidates | 800 |
| Maximum survivors | 32 |
| Maximum expression nodes | 64 |
| Maximum expression depth | 16 |

Additional bounds constrain intermediate expression pools and motion-related search.

## Structural Revision

The expression tree representation provides a foundation for future hypothesis revision through changes to individual parameters, predicates, primitive calls, and subtrees.

Structural revision is not yet implemented in the consolidated symbolic solver.

## V6c: Concept Expansion and Generalized Synthesis

V6c separates symbolic expressiveness from the mechanisms used
to construct hypotheses.

Five additional primitives represent distinct color counts,
regional color frequencies, and relative spatial positions.

Generalized synthesis introduces two complementary mechanisms:

- Type-directed composition constructs expressions from
  compatible primitive signatures and intermediate expressions.
- Structural generalization replaces individual subexpressions
  with type-compatible alternatives while preserving the
  surrounding expression tree.

Computed alternatives that reproduce observed literal values
are prioritized during literal abstraction. Alternative
explanations are retained independently rather than collapsed
solely because their observed values are identical.

All complete hypotheses remain subject to exact consistency
verification across observed demonstrations.

### Experimental Configurations

| Configuration | New concepts | Generalized synthesis |
|---|---|---|
| v6_extended_800 | No | No |
| v6_concepts_800 | Yes | No |
| v6_generalized_800 | No | Yes |
| v6_combined_800 | Yes | Yes |

All configurations use a maximum of 800 evaluated candidates
and 32 surviving hypotheses.

Intermediate composition has independent search bounds, and
its evaluation cost is recorded separately from complete
hypothesis evaluation.

Structural generalization is a foundation for persistent,
failure-guided hypothesis revision. It does not yet maintain
knowledge acquired from rejected hypotheses across successive
demonstrations.

## V7: Structural Hypothesis Revision

V7 does not introduce new symbolic primitives or expression
types. Instead, it reuses V6c's typed expression trees and
generalization mechanisms.

Structural substitution replaces an individual expression
subtree with a type-compatible alternative.

Anchored composition constructs a larger symbolic expression
around an existing hypothesis, preserving that hypothesis as
an immediate argument of a new transformation.

Observed failure evidence influences the order in which
candidate modifications are explored. Applicability failures
can identify execution locations, while shape and pixel
discrepancies provide heuristic preferences for relevant
symbolic types and replacement values.

Every revised expression must remain well-typed and satisfy
all observed demonstrations before entering the version space.

Revision does not guarantee successful recovery. Its purpose
is to investigate whether knowledge acquired from failed
hypotheses can improve subsequent hypothesis construction.