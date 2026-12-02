"""Core harness: move one answer-bearing item through a list of distractors."""

import random
import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Sample:
    question: str
    answer: str
    target: Any             # the item containing the answer
    distractors: list[Any]  # all the other items


@dataclass
class PositionTest:
    model: Callable[[str], str]  # prompt -> completion
    format_context: Callable[[list], str] = lambda items: "\n".join(map(str, items))
    instruction: str = "Answer using only the context. Reply with the answer only."
    question_at: str = "end"     # "start", "end" or "both"
    n_positions: int = 10        # how many target positions to test
    seed: int = 0

    def __post_init__(self):
        if self.question_at not in ("start", "end", "both"):
            raise ValueError(f"question_at must be start, end or both, not {self.question_at!r}")
        if self.n_positions < 2:
            raise ValueError("n_positions must be at least 2")

    def build_prompt(self, sample: Sample, position: int, sample_id: int) -> str:
        items = list(sample.distractors)
        # Same distractor order for every position: only the target moves
        random.Random(f"{self.seed}-{sample_id}").shuffle(items)
        items.insert(position, sample.target)

        question = f"Question: {sample.question}"
        parts = [self.instruction]
        if self.question_at in ("start", "both"):
            parts.append(question)
        parts.append(self.format_context(items))
        if self.question_at in ("end", "both"):
            parts.append(question)
        parts.append("Answer:")
        return "\n\n".join(parts)

    def is_correct(self, output: str, answer: str) -> bool:
        """The answer must appear as whole words in the first line of the output."""
        lines = output.strip().splitlines()
        if not lines:
            return False
        pattern = rf"(?<!\w){re.escape(answer.strip())}(?!\w)"
        return re.search(pattern, lines[0], re.IGNORECASE) is not None

    def positions(self, n_distractors: int) -> list[int]:
        """Evenly spaced insertion indices from first to last, without duplicates."""
        step = n_distractors / (self.n_positions - 1)
        return sorted({round(i * step) for i in range(self.n_positions)})

    def run(self, samples: list[Sample]) -> list[dict]:
        count_tokens = getattr(self.model, "count_tokens", None)
        results = []
        for sample_id, sample in enumerate(samples):
            last = len(sample.distractors)
            for position in self.positions(last):
                prompt = self.build_prompt(sample, position, sample_id)
                output = self.model(prompt)
                results.append({
                    "sample_id": sample_id,
                    "position": position,
                    "rel_position": position / last if last else 0.0,
                    "question_at": self.question_at,
                    "prompt_tokens": count_tokens(prompt) if count_tokens else None,
                    "answer": sample.answer,
                    "output": output,
                    "correct": self.is_correct(output, sample.answer),
                })
        return results
