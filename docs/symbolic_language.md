# Symbolic Language Specification

## 1. Status

Version: V6

Status: Proposed / In Development

This document describes the intended symbolic language architecture.

Examples illustrate the intended semantics and are not necessarily
implemented Python interfaces. Concrete interfaces will be documented
as their implementations are completed.

## 2. Motivation

The existing ARC reasoning architecture represents hypotheses primarily
through predefined transformation operators, selectors, concepts, and
literal parameters.

Although these representations are symbolic, their expressive capabilities
are constrained by their predefined structure.

For example:

    ObjectOperator(
        action="translate",
        offset=(0, 3)
    )

This representation can describe a fixed displacement but cannot directly
describe an arbitrary computation that derives the displacement from
relationships within the current input.

The symbolic language introduces recursively composable expressions.

For example:

    Translate(
        object,
        Subtract(
            PositionOf(reference),
            PositionOf(object)
        )
    )

The transformation remains conceptually identical, but its parameters
are computed dynamically during execution.

## 3. Design Objectives

The symbolic language should provide:

- Explicit value types.
- Immutable expression structures.
- Recursive composition.
- Extensible primitive definitions.
- Static type validation.
- Deterministic evaluation.
- Runtime variable bindings.
- Controlled execution failures.
- Inspectable program structures.
- Compatibility with existing ARC representations.

The language should not introduce arbitrary Python execution, unrestricted
recursion, or unrestricted control flow.

## 4. Symbolic Types

Symbolic types describe the semantic categories of values used by
expressions.

Types are distinct from their underlying Python representations.

For example, a Color and an Integer may both be represented internally
using Python integers while remaining semantically distinct.

### 4.1 Proposed Type Vocabulary

| Type | Description |
|---|---|
| Boolean | Logical truth value |
| Integer | Discrete numerical value |
| Color | ARC color identifier between 0 and 9 |
| Grid | Two-dimensional ARC color grid |
| Position | Absolute row-column coordinate |
| Vector | Relative row-column displacement |
| Cell | Position associated with a color |
| Object | Represented collection of occupied cells |
| ObjectSet | Collection of represented objects |
| Region | Collection of spatial positions |
| MultiColorObject | Connected object preserving individual cell colors |
| MultiColorObjectSet | Collection of multicolor objects |

Monochromatic and multicolor objects are represented using distinct symbolic types. Although they share geometric properties, their color semantics differ. The symbolic language reuses the existing ARCObject and MultiColorObject implementations without duplicating their
representation logic.

Additional types may be introduced when required by subsequent
representation extensions.

Potential extensions include groups, patterns, bounding boxes, and
generic collections.

The initial type vocabulary does not imply that every corresponding
primitive or runtime representation is immediately available.

### 4.2 Type Compatibility

Expression arguments must match the types required by their enclosing
primitive.

Implicit conversions between unrelated symbolic types should be avoided.

For example:

    Add(Integer, Integer) -> Integer

    Translate(Object, Vector) -> Object

The following expression is invalid:

    Translate(Object, Color)

Positions and vectors should remain distinguishable even when both
are represented using pairs of integers.

Similarly, Boolean values should not be implicitly accepted as Integer
values merely because Python implements Boolean as an Integer subclass.

### 4.3 Runtime Value Validation

Static expression validation determines whether an expression is
well-typed.

Runtime validation determines whether a concrete value conforms to
the declared symbolic type.

For example:

    Color(3)  -> Valid
    Color(12) -> Invalid

Static type compatibility alone does not guarantee that an expression
can execute successfully on every input.

## 5. Expressions

An expression is an executable symbolic computation that produces
a value.

Expressions are represented as abstract syntax trees.

An expression should be:

- Immutable.
- Structurally inspectable.
- Deterministic.
- Recursively composable.
- Comparable through structural equality.
- Hashable when its contained values support a stable immutable
  representation.

Mutable runtime objects should not be stored directly inside expression
trees.

### 5.1 Literal Expressions

A literal represents a constant symbolic value.

Examples:

    Integer(3)

    Boolean(True)

    Color(2)

    Vector(0, 3)

Literals should explicitly identify their symbolic types.

Initial literal support should prioritize immutable scalar and spatial
values.

### 5.2 Variable Expressions

A variable represents a named value resolved through an execution
context.

Conceptual examples:

    Variable("grid", Grid)

    Variable("object", Object)

    Variable("reference", Object)

Variables allow expressions to access runtime information without storing
example-specific values in their symbolic structure.

A variable must resolve to a value compatible with its declared type.

Unbound variables should produce a controlled failure.

### 5.3 Primitive Call Expressions

A primitive call represents the application of a registered operation
to one or more child expressions.

Example:

    Call(
        "add",
        Integer(2),
        Integer(3)
    )

Primitive calls may contain other primitive calls as arguments.

Example:

    Equal(
        Add(Integer(2), Integer(3)),
        Integer(5)
    )

The expression tree is:

    Equal
    |
    +-- Add
    |   |
    |   +-- Integer(2)
    |   |
    |   +-- Integer(3)
    |
    +-- Integer(5)

Evaluation proceeds recursively from child expressions toward their
enclosing primitive calls.

### 5.4 Expression Identity

Two expressions with equivalent structures should compare equally.

For example:

    Add(Integer(2), Integer(3))

and:

    Add(Integer(2), Integer(3))

represent the same symbolic structure.

However:

    Add(Integer(3), Integer(2))

may initially represent a different structure despite being semantically
equivalent for integer addition.

Semantic normalization and algebraic simplification are deferred until
required by subsequent synthesis or ranking mechanisms.

## 6. Execution Context

The execution context provides runtime values required by expressions.

Its responsibilities include:

- Providing the current input grid.
- Resolving named variables.
- Associating variables with symbolic types.
- Validating runtime bindings.
- Supporting isolated evaluation environments.

Conceptually:

    context = {
        "grid": input_grid,
        "object": selected_object,
        "reference": reference_object
    }

Expression evaluation should not modify variable bindings implicitly.

Inputs should not be mutated by registered primitives.

If an operation modifies a grid or represented entity, it should return
a new value or otherwise use explicitly isolated execution state.

The same expression should be executable against different contexts
without modifying its symbolic structure.

This property is essential for evaluating a single hypothesis across
multiple ARC demonstrations.

## 7. Primitive Registry

A primitive is a named computational operation available within the
symbolic language.

The primitive registry connects symbolic expressions to concrete
implementations.

Each primitive definition should specify:

- Unique name.
- Accepted argument types.
- Return type.
- Execution implementation.

Optional metadata may be introduced for later synthesis requirements.

### 7.1 Example Primitive Definition

Conceptually:

    Primitive(
        name="area",
        input_types=(Object,),
        return_type=Integer,
        implementation=object_area
    )

The implementation may reuse an existing representation property:

    def object_area(obj):
        return obj.area

The symbolic language does not need to understand how the object area
was originally calculated.

### 7.2 Registry Requirements

The registry should:

- Reject duplicate primitive names.
- Provide deterministic primitive lookup.
- Reject unknown primitive names.
- Validate primitive definitions.
- Expose registered signatures for future synthesis.
- Prevent expression trees from directly invoking arbitrary Python code.

Only operations explicitly registered within the language should be
available to generated expressions.

### 7.3 Type Signatures

Primitive signatures specify which symbolic values can be composed.

Examples:

    Area(Object) -> Integer

    ColorOf(Object) -> Color

    Add(Integer, Integer) -> Integer

    GreaterThan(Integer, Integer) -> Boolean

    Translate(Object, Vector) -> Object

These signatures provide a foundation for both expression validation
and future type-directed synthesis.

The initial registry may use fixed signatures and explicitly named
operations.

Generic signatures, overloaded operations, and higher-order expressions
may be introduced as later stages require them.

## 8. Static Validation

Static validation determines whether an expression is structurally and
semantically well-typed without executing its computational primitives.

Validation should check:

- Supported expression structures.
- Literal value validity.
- Variable declaration compatibility.
- Registered primitive names.
- Primitive argument counts.
- Argument type compatibility.
- Expected return types.

For example:

    Add(Integer(2), Integer(3))

is well-typed because both arguments match the primitive signature.

The following expression is invalid:

    Add(Integer(2), Color(3))

even if the corresponding Python values could technically be added.

### 8.1 Validation Result

Successful validation should determine the resulting symbolic type
of an expression.

For example:

    Add(Integer(2), Integer(3)) -> Integer

    GreaterThan(
        Area(object_a),
        Area(object_b)
    ) -> Boolean

An ARC hypothesis should eventually be validated against the expected
return type Grid.

Intermediate expressions may return any supported symbolic type.

### 8.2 Validation Limitations

Static validation cannot determine whether every well-typed expression
will execute successfully on every ARC grid.

For example:

    ArgMax(empty_object_set, Area)

may be structurally well-typed while being undefined for a particular
input.

Runtime applicability must be handled separately.

## 9. Interpreter

The interpreter evaluates symbolic expressions using an execution
context and primitive registry.

Its responsibilities include:

- Resolving literal values.
- Resolving variable bindings.
- Recursively evaluating primitive arguments.
- Executing registered primitive implementations.
- Validating returned runtime values.
- Reporting controlled execution failures.

Conceptual evaluation:

    evaluate(expression, context, registry)

### 9.1 Recursive Evaluation

For the expression:

    Equal(
        Add(Integer(2), Integer(3)),
        Integer(5)
    )

the interpreter performs the following computations:

1. Resolve the literal values 2 and 3.
2. Execute Add to produce 5.
3. Resolve the literal value 5.
4. Execute Equal.
5. Return True.

The interpreter should not contain specialized logic for every ARC
primitive.

New primitives should be introduced through the registry rather than
through modifications to the interpreter.

### 9.2 Evaluation Semantics

Initial primitive calls should use eager argument evaluation.

Each child expression is evaluated before the enclosing primitive is
executed.

This design is sufficient for ordinary arithmetic, attribute access,
spatial computations, and transformations.

Later control-flow expressions, variable binding, and higher-order
collection operations may require specialized evaluation semantics.

For example, a conditional expression should not necessarily evaluate
both branches.

These constructs should be introduced explicitly rather than implemented
through ambiguous behavior in ordinary primitive calls.

### 9.3 Execution Failures

The interpreter must distinguish invalid program execution from valid
symbolic results.

Examples of expected execution failures include:

- Unbound variables.
- Invalid runtime value types.
- Undefined spatial operations.
- Empty required collections.
- Ambiguous unique-object selections.
- Invalid transformation parameters.
- Out-of-bounds transformations.

Expected applicability failures should be represented through a controlled
error mechanism.

Unexpected programming errors should not be silently converted into
ordinary hypothesis rejection.

The exact exception hierarchy will be established during implementation.

## 10. Compositional Reasoning

The expressive capability of the language arises from the composition
of primitive computations.

For example, rather than defining a specialized relationship:

    twice_the_area(object_a, object_b)

the relationship can be constructed from reusable expressions:

    Equal(
        Area(object_a),
        Multiply(
            Integer(2),
            Area(object_b)
        )
    )

This representation can be modified by replacing individual subexpressions
without changing the entire program.

For example:

    Equal(Area(a), Multiply(Integer(3), Area(b)))

or:

    GreaterThan(Area(a), Area(b))

This compositional structure provides a foundation for future structural
hypothesis revision.

## 11. Proposed Primitive Families

The following primitive families are planned for later implementation.

| Family | Example Primitives |
|---|---|
| Entity extraction | Objects, Cells, OccupiedRegion |
| Attributes | Area, Width, Height, ColorOf, PositionOf |
| Logic | Equal, And, Or, Not |
| Comparison | LessThan, GreaterThan |
| Arithmetic | Add, Subtract, Multiply, Abs |
| Selection | Filter, ArgMax, ArgMin, Unique |
| Collections | Count, GroupBy, Map |
| Spatial | Union, Intersection, Difference, BoundingBox |
| Transformations | Translate, Recolor, Crop, Rotate, Reflect |
| Construction | EmptyGrid, Fill, Overlay, Render |

These primitives describe intended capabilities rather than a finalized
implementation contract.

Primitive signatures and runtime behavior must be documented when
implemented.

Special attention should be given to:

- Empty collections.
- Selection ties.
- Coordinate conventions.
- Object and region boundaries.
- Transformation collisions.
- Background color assumptions.
- Grid mutation and copying.
- Deterministic execution.

## 12. Dynamic Parameterization

Transformation arguments may themselves be symbolic computations.

For example, a fixed recoloring operation:

    Recolor(object, Color(3))

can be generalized to:

    Recolor(object, ColorOf(reference))

Similarly, a fixed displacement:

    Translate(object, Vector(0, 3))

can be generalized to:

    Translate(
        object,
        Subtract(
            PositionOf(reference),
            PositionOf(object)
        )
    )

The symbolic program remains unchanged across demonstrations while
its computed parameters depend on the current input.

This allows one hypothesis to represent a family of related concrete
transformations.

## 13. Integration with Existing Representations

The language should reuse existing ARC representations wherever practical.

Examples include:

- Object extraction from `objects.py`.
- Multicolor extraction from `multicolor.py`.
- Spatial computations from `relations.py`.
- Geometric transformations from `pixels.py`.
- Reusable transformation logic from `operators.py`.

The existing representation modules should remain independent of
symbolic expression execution.

Primitive implementations act as adapters between the language and
these existing computational capabilities.

## 14. Hypothesis Integration

An expression-based hypothesis should eventually provide an executable
interface compatible with the existing reasoning system.

Conceptually:

    SymbolicProgram(
        expression=output_expression
    )

The expression must produce an ARC-compatible Grid value.

For each demonstration, the program should:

1. Construct or receive an execution context.
2. Bind the current input grid.
3. Evaluate the symbolic expression.
4. Return the resulting output grid.
5. Allow the reasoning system to compare the result against the
   expected output.

Existing candidate hypothesis verification should remain applicable
to expression-based programs.

Hypothesis complexity redesign is outside the initial language scope.

## 15. Future Structural Revision

Expression trees provide a representation in which hypotheses can be
modified structurally.

Potential future revision operations include:

- Replacing literal values with computed expressions.
- Replacing primitive calls.
- Refining predicates.
- Generalizing selection constraints.
- Introducing relational references.
- Extending program composition.
- Replacing or extending subexpressions.

For example:

    Translate(object, Vector(0, 3))

may be revised into:

    Translate(
        object,
        Subtract(
            PositionOf(reference),
            PositionOf(object)
        )
    )

The current V6 implementation will establish the representational
foundation for these operations.

Automatic counterexample-driven structural revision will be investigated
in a subsequent architectural version.

## 16. Testing Requirements

The language foundation should be tested independently of ARC synthesis.

### 16.1 Type Tests

- Valid symbolic type definitions.
- Valid runtime values.
- Invalid runtime values.
- Distinction between Boolean and Integer.
- Distinction between Color and Integer.
- Distinction between Position and Vector.

### 16.2 Expression Tests

- Literal construction.
- Variable construction.
- Nested primitive calls.
- Immutability.
- Structural equality.
- Hashability of supported expression structures.

### 16.3 Context Tests

- Variable registration.
- Variable lookup.
- Missing variable handling.
- Invalid binding handling.
- Context isolation.

### 16.4 Registry Tests

- Primitive registration.
- Primitive lookup.
- Duplicate registration rejection.
- Unknown primitive handling.
- Invalid primitive signatures.

### 16.5 Validation Tests

- Valid expressions.
- Nested expression validation.
- Invalid argument counts.
- Invalid argument types.
- Unknown primitives.
- Variable declaration mismatches.
- Incorrect expected return types.

### 16.6 Interpreter Tests

- Literal evaluation.
- Variable evaluation.
- Primitive execution.
- Nested expression execution.
- Invalid runtime return values.
- Controlled execution failures.
- Input preservation.
- Deterministic evaluation across contexts.

### 16.7 Regression Tests

The introduction of the symbolic language must not alter existing
V5 solver behavior.

Existing unit and integration tests should continue to pass throughout
V6 development.

## 17. Implementation Boundaries

The initial language foundation does not implement:

- Automatic hypothesis synthesis.
- Structural hypothesis revision.
- Advanced hypothesis ranking.
- Complexity-function redesign.
- Unrestricted loops or recursion.
- Neural or neurosymbolic reasoning.

These capabilities are intentionally separated from language construction
to support controlled architectural development and experimental
evaluation.