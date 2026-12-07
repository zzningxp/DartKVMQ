"""GPQA (simple-evals protocol) task.

Matches OpenAI simple-evals `gpqa_eval.py`:
  - data: data/gpqa/gpqa_{diamond,main}.csv (nothing is downloaded: the
    file is on disk, or was put there from ModelScope)
  - rng = random.Random(0); optional rng.sample(num_examples);
    per-example permutation = rng.sample(range(4), 4)
  - prompt: QUERY_TEMPLATE_MULTICHOICE (answer letter on last line)
  - score: regex (?i)Answer\\s*:\\s*\\$?([A-D])\\$?
"""
from __future__ import annotations

import random
import re

_QUERY = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}"""
_ANS_RE = re.compile(r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?")


class GpqaTask:
    name = "gpqa"

    def __init__(self, variant: str = "diamond", num_examples: int | None = None):
        import os

        import pandas as pd
        local = os.path.join("data", "gpqa", f"gpqa_{variant}.csv")
        if not os.path.exists(local):
            raise FileNotFoundError(
                f"{local} not found: get GPQA ({variant}) from ModelScope and "
                "save it there")
        df = pd.read_csv(local)
        examples = [row.to_dict() for _, row in df.iterrows()]
        rng = random.Random(0)
        if num_examples:
            examples = rng.sample(examples, min(num_examples, len(examples)))
        self.examples = [dict(e, permutation=rng.sample(range(4), 4))
                         for e in examples]

    def samples(self, n: int):
        out = []
        for i, row in enumerate(self.examples[:n]):
            choices = [row["Correct Answer"], row["Incorrect Answer 1"],
                       row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
            choices = [choices[j] for j in row["permutation"]]
            correct = "ABCD"[choices.index(row["Correct Answer"])]
            prompt = _QUERY.format(Question=row["Question"], A=choices[0],
                                   B=choices[1], C=choices[2], D=choices[3])
            out.append({"prompt": prompt, "answer": correct,
                        "meta": {"id": i}})
        return out

    @classmethod
    def score(cls, sample, generated_text: str):
        m = _ANS_RE.search(generated_text)
        pred = m.group(1).upper() if m else None
        return {"pred": pred, "correct": pred == sample["answer"]}
