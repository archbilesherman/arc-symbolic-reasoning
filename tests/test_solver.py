import numpy as np
import pytest

from src.solver import (
    solve_task,
    predict_two,
    valid_arc_prediction,
)


def test_symbolic_solver():
    task = {
        "train": [
            {
                "input": [[1, 0], [2, 3]],
                "output": [[0, 3], [1, 2]],
            },
            {
                "input": [[4, 5], [0, 6]],
                "output": [[5, 6], [4, 0]],
            },
        ],
        "test": [
            {"input": [[7, 0], [8, 9]]},
        ],
    }

    answers, survivors, history = solve_task(task)

    expected = [[0, 9], [7, 8]]

    assert expected in (
        answers[0]["attempt_1"],
        answers[0]["attempt_2"],
    )

    assert survivors
    assert all(
        h.representation == "symbolic"
        for h in survivors
    )

    assert len(history) == 1
    assert history[0]["examples_seen"] == 2
    assert history[0]["symbolic_synthesis_triggered"]
    assert history[0]["total_survivors"] == len(survivors)


def test_survivors_are_consistent():
    task = {
        "train": [
            {
                "input": [[1, 0], [2, 3]],
                "output": [[0, 1], [3, 2]],
            },
            {
                "input": [[4, 5], [0, 6]],
                "output": [[5, 4], [6, 0]],
            },
        ],
        "test": [
            {"input": [[7, 8], [0, 9]]},
        ],
    }

    _, survivors, _ = solve_task(task)

    assert survivors

    for hypothesis in survivors:
        for example in task["train"]:
            prediction = hypothesis.apply(example["input"])

            assert np.array_equal(
                prediction, example["output"]
            )


def test_empty_version_space_fallback():
    grid = [[1, 2], [0, 3]]

    prediction = predict_two(grid, [])

    assert prediction["attempt_1"] == grid
    assert prediction["attempt_2"] == grid


@pytest.mark.parametrize(
    "grid",
    [
        None,
        [],
        [1, 2, 3],
        [[-1]],
        [[10]],
        [[1.5]],
        np.zeros((31, 1), dtype=int),
    ],
)
def test_invalid_predictions(grid):
    assert not valid_arc_prediction(grid)


def test_valid_prediction():
    assert valid_arc_prediction([[0, 1], [2, 9]])