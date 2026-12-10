"""Tests for automatic symbolic hypothesis discovery."""

import numpy as np
import pytest

from src.symbolic import (
    SymbolicType,
    ExecutionContext,
    evaluate,
    validate_expression,
    format_expression,
    ApplicabilityError,
)

from src.primitives import build_registry

from src.symbolic.synthesis_grammar import (
    base_region_expressions,
    region_expressions,
    expression_size,
    expression_depth,
    unique_expressions,
    bounded_expressions,
)

from src.symbolic.synthesis import (
    SynthesisConfig,
    SymbolicSynthesizer,
    synthesize,
)


T = SymbolicType


def demonstration(input_grid, output_grid):
    return {
        "input": input_grid,
        "output": output_grid,
    }


SYNTHESIS_CHALLENGES = [
    pytest.param(
        [
            demonstration(
                [[1, 0, 1]],
                [[5, 0, 5]],
            ),
            demonstration(
                [[0, 3, 3]],
                [[0, 5, 5]],
            ),
        ],
        demonstration(
            [[7, 7], [0, 7]],
            [[5, 5], [0, 5]],
        ),
        id="dynamic-source-recolor",
    ),
    pytest.param(
        [
            demonstration(
                [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
                [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
            ),
            demonstration(
                [[2, 2, 0], [2, 0, 0]],
                [[2, 2, 0], [2, 2, 0]],
            ),
        ],
        demonstration(
            [[0, 3, 3], [0, 3, 0]],
            [[0, 3, 3], [0, 3, 3]],
        ),
        id="rectangle-completion",
    ),
    pytest.param(
        [
            demonstration(
                [[1, 1, 0, 2], [1, 0, 0, 2]],
                [[2], [2]],
            ),
            demonstration(
                [[4, 4, 4, 0], [0, 0, 0, 7]],
                [[7]],
            ),
        ],
        demonstration(
            [[3, 0, 8, 8], [3, 0, 8, 0], [0, 0, 8, 0]],
            [[3], [3]],
        ),
        id="dynamic-color-crop",
    ),
    pytest.param(
        [
            demonstration(
                [[2, 0, 0, 1, 1], [0, 0, 0, 1, 1]],
                [[0, 0, 2, 1, 1], [0, 0, 0, 1, 1]],
            ),
            demonstration(
                [[0, 0, 3, 3], [0, 0, 3, 3], [4, 0, 0, 0]],
                [[0, 4, 3, 3], [0, 0, 3, 3], [0, 0, 0, 0]],
            ),
        ],
        demonstration(
            [[0, 0, 0, 6], [0, 0, 0, 6], [0, 5, 0, 6]],
            [[0, 0, 5, 6], [0, 0, 0, 6], [0, 0, 0, 6]],
        ),
        id="relative-movement",
    ),
    pytest.param(
        [
            demonstration(
                [[1, 0, 2, 0, 3, 3]],
                [[1, 0, 2, 0, 0, 0]],
            ),
            demonstration(
                [
                    [1, 1, 0, 2, 2, 0, 3],
                    [1, 0, 0, 2, 0, 0, 3],
                ],
                [
                    [1, 1, 0, 2, 2, 0, 0],
                    [1, 0, 0, 2, 0, 0, 0],
                ],
            ),
        ],
        demonstration(
            [
                [4, 4, 0, 6, 0, 7, 7],
                [0, 0, 0, 6, 0, 0, 0],
            ],
            [
                [4, 4, 0, 0, 0, 7, 7],
                [0, 0, 0, 0, 0, 0, 0],
            ],
        ),
        id="shape-grouping",
    ),
    pytest.param(
        [
            demonstration(
                [[1, 1, 0, 2]],
                [[1] * 4 for _ in range(2)],
            ),
            demonstration(
                [[3, 0, 4, 4, 0, 5]],
                [[4] * 6 for _ in range(3)],
            ),
        ],
        demonstration(
            [[6, 0, 7, 7, 7, 0, 8, 0, 9]],
            [[7] * 12 for _ in range(4)],
        ),
        id="dynamic-scaling",
    ),
    pytest.param(
        [
            demonstration(
                [[1, 0, 1, 1, 0, 2, 2, 2]],
                [[5, 0, 1, 1, 0, 2, 2, 2]],
            ),
            demonstration(
                [[3, 3, 0, 3, 0, 4, 0, 4, 4, 4]],
                [[3, 3, 0, 5, 0, 5, 0, 4, 4, 4]],
            ),
        ],
        demonstration(
            [[6, 0, 6, 6, 0, 6, 6, 6, 0, 7, 7]],
            [[5, 0, 5, 5, 0, 6, 6, 6, 0, 7, 7]],
        ),
        id="relational-recoloring",
    ),
]


@pytest.fixture(scope="module")
def registry():
    return build_registry()


def predicts_example(expression, example, registry):
    context = ExecutionContext.from_grid(example["input"])

    try:
        result = evaluate(
            expression,
            context,
            registry,
            expected_type=T.GRID,
        )
    except ApplicabilityError:
        return False

    return np.array_equal(result, example["output"])


# Grammar validation

def test_base_region_grammar_is_well_typed(registry):
    expressions = tuple(
        base_region_expressions((0, 1, 2, 3))
    )

    assert expressions

    for expression in expressions:
        assert validate_expression(
            expression,
            registry,
            {"grid": T.GRID},
        ) is T.REGION


def test_composed_region_grammar_is_well_typed(registry):
    expressions = tuple(
        region_expressions((0, 1, 2, 3))
    )

    assert expressions

    for expression in expressions:
        assert validate_expression(
            expression,
            registry,
            {"grid": T.GRID},
        ) is T.REGION


def test_structural_deduplication():
    expressions = list(
        base_region_expressions((0, 1, 2))
    )

    duplicated = expressions + expressions

    result = tuple(unique_expressions(duplicated))

    assert len(result) == len(set(expressions))
    assert len(result) == len(set(result))


def test_bounded_grammar():
    expressions = bounded_expressions(
        region_expressions((0, 1, 2, 3)),
        limit=10,
        max_nodes=12,
        max_depth=6,
    )

    assert 0 < len(expressions) <= 10

    assert all(
        expression_size(expression) <= 12
        and expression_depth(expression) <= 6
        for expression in expressions
    )


# Synthesis configuration

@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_candidates": 0},
        {"max_survivors": -1},
        {"max_nodes": 0},
        {"max_regions": 0},
        {"max_motion_sources": 0},
        {"max_candidates": 1.5},
        {"max_candidates": True},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SynthesisConfig(**kwargs)


def test_empty_observation_set():
    with pytest.raises(ValueError):
        synthesize([])


# Search bounds

def test_candidate_limit():
    examples = [
        demonstration(
            [[1, 2]],
            [[1, 2]],
        ),
    ]

    result = synthesize(
        examples,
        config=SynthesisConfig(
            max_candidates=1,
        ),
    )

    assert result.candidates_tested == 1
    assert result.stop_reason == "candidate_limit"


def test_survivor_limit():
    examples = [
        demonstration(
            [[1, 2]],
            [[1, 2]],
        ),
    ]

    result = synthesize(
        examples,
        config=SynthesisConfig(
            max_survivors=1,
        ),
    )

    assert len(result.expressions) == 1
    assert result.stop_reason == "survivor_limit"


def test_unsuccessful_bounded_search():
    examples = [
        demonstration(
            [[1, 2]],
            [[3, 4]],
        ),
    ]

    result = synthesize(
        examples,
        config=SynthesisConfig(
            max_candidates=1,
        ),
    )

    assert result.expressions == ()
    assert result.candidates_tested == 1


def test_search_respects_expression_bounds():
    config = SynthesisConfig(
        max_nodes=8,
        max_depth=4,
        max_candidates=50,
    )

    result = synthesize(
        [
            demonstration(
                [[1, 2]],
                [[2, 1]],
            ),
        ],
        config=config,
    )

    assert result.expressions

    for expression in result.expressions:
        assert expression_size(expression) <= config.max_nodes
        assert expression_depth(expression) <= config.max_depth


# Determinism and consistency

def test_synthesis_is_deterministic():
    examples = [
        demonstration(
            [[1, 0, 1]],
            [[5, 0, 5]],
        ),
    ]

    config = SynthesisConfig(
        max_candidates=30,
        max_survivors=8,
    )

    first = synthesize(examples, config=config)
    second = synthesize(examples, config=config)

    assert first.expressions == second.expressions
    assert first.candidates_tested == second.candidates_tested
    assert first.example_evaluations == second.example_evaluations
    assert first.intermediate_evaluations == second.intermediate_evaluations
    assert first.stop_reason == second.stop_reason


def test_repeated_search_on_same_engine():
    engine = SymbolicSynthesizer(
        [
            demonstration(
                [[1, 2]],
                [[2, 1]],
            ),
        ],
        config=SynthesisConfig(max_candidates=30),
    )

    first = engine.search()
    second = engine.search()

    assert first == second


def test_applicability_failures_do_not_abort_search(registry):
    examples = [
        demonstration(
            [[0, 0], [0, 0]],
            [[0, 0], [0, 0]],
        ),
    ]

    result = synthesize(examples)

    assert result.expressions

    assert all(
        predicts_example(expression, examples[0], registry)
        for expression in result.expressions
    )


def test_implementation_errors_are_not_silenced(monkeypatch):
    from src.symbolic import Primitive, Call

    engine = SymbolicSynthesizer([
        demonstration([[1]], [[1]]),
    ])

    def broken():
        raise RuntimeError("Implementation defect")

    engine.registry.register(
        Primitive(
            "broken",
            (),
            T.GRID,
            broken,
        )
    )

    monkeypatch.setattr(
        engine,
        "_candidate_stream",
        lambda: iter((Call("broken"),)),
    )

    with pytest.raises(RuntimeError, match="Implementation defect"):
        engine.search()


# Automatic hypothesis discovery

@pytest.mark.parametrize(
    "training, held_out",
    SYNTHESIS_CHALLENGES,
)
def test_automatic_symbolic_discovery(
    registry,
    training,
    held_out,
):
    config = SynthesisConfig()

    # The held-out demonstration is never supplied to synthesis.
    result = synthesize(
        training,
        config=config,
    )

    assert result.expressions, (
        f"No consistent hypothesis discovered after "
        f"{result.candidates_tested} candidates"
    )

    assert result.candidates_tested <= config.max_candidates
    assert len(result.expressions) <= config.max_survivors
    assert len(result.expressions) == len(set(result.expressions))

    for expression in result.expressions:
        assert validate_expression(
            expression,
            registry,
            {"grid": T.GRID},
            expected_type=T.GRID,
        ) is T.GRID

        for example in training:
            assert predicts_example(
                expression,
                example,
                registry,
            ), format_expression(expression)

    generalizing = [
        expression
        for expression in result.expressions
        if predicts_example(
            expression,
            held_out,
            registry,
        )
    ]

    assert generalizing, (
        "Consistent hypotheses were discovered, but none generalized.\n"
        + "\n".join(
            format_expression(expression)
            for expression in result.expressions
        )
    )


def test_search_statistics():
    examples = [
        demonstration(
            [[1, 0, 1]],
            [[5, 0, 5]],
        ),
        demonstration(
            [[0, 3, 3]],
            [[0, 5, 5]],
        ),
    ]

    result = synthesize(
        examples,
        config=SynthesisConfig(max_candidates=50),
    )

    assert result.candidates_tested > 0
    assert result.intermediate_evaluations > 0

    assert (
        result.candidates_tested
        <= result.example_evaluations
        <= result.candidates_tested * len(examples)
    )

    assert result.stop_reason in {
        "grammar_exhausted",
        "candidate_limit",
        "survivor_limit",
    }

def test_candidate_tracing_preserves_search_behavior():
    examples = [
        demonstration(
            [[1, 2]],
            [[2, 1]],
        ),
        demonstration(
            [[3, 4]],
            [[4, 3]],
        ),
    ]

    config = SynthesisConfig(
        max_candidates=50,
        max_survivors=8,
    )

    baseline = SymbolicSynthesizer(
        examples,
        config=config,
    ).search()

    trace = []

    instrumented = SymbolicSynthesizer(
        examples,
        config=config,
    ).search(candidate_trace=trace)

    assert baseline == instrumented

    assert len(trace) == instrumented.candidates_tested

    assert {
        expression
        for expression, consistent in trace
        if consistent
    } == set(instrumented.expressions)