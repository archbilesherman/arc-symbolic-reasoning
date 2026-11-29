from dataclasses import dataclass

import numpy as np

from .symbolic.program import SymbolicProgram
from .symbolic.synthesis_grammar import expression_size


@dataclass(frozen=True)
class CandidateHypothesis:
    program: SymbolicProgram
    representation: str
    complexity: int
    label: str
    parent_label: str | None = None

    def apply(self, grid) -> np.ndarray | None:
        return self.program.apply(grid)


def make_hypothesis(program: SymbolicProgram) -> CandidateHypothesis:
    
    return CandidateHypothesis(
        program=program,
        representation="symbolic",
        complexity=expression_size(program.expression),
        label=f"symbolic:{program.label}",
    )