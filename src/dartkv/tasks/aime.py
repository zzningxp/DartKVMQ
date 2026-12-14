"""AIME-24 task (paper main-table alignment, 2026-11-15).

Dataset: HuggingFaceH4/aime_2024 (30 problems, integer answers 0-999).
Prompt: DeepSeek-R1 recommended reasoning prompt. Score: exact integer
match on the last boxed/number in the generation (paper judge.py口径的
贪心简化版).
"""
from __future__ import annotations

import re

_TEMPLATE = (
    "{problem}\n\nPlease reason step by step, and put your final answer "
    "within \\boxed{{}}."
)
_BOX_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_DOT_ZERO_RE = re.compile(r"\.0+$")
_ANS_RE = re.compile(r"final answer|answer is")


class AimeTask:
    name = "aime"

    def __init__(self, year: str = "2024", seed: int = 20260604,
                 official_dir: str | None = None):
        # official_dir: PM-KVQ's datasets/aime (I/II .tex + answers.csv).
        # Phase A must use exactly these files; the HF mirror differs in
        # whitespace (534 vs 520 chars for problem 1).
        self.official_dir = official_dir
        if official_dir is None:
            from datasets import load_dataset
            self.ds = load_dataset("HuggingFaceH4/aime_2024", split="train")

    def samples(self, n: int):
        if self.official_dir:
            import os
            import pandas as pd
            out = []
            for subset in ("aime_2024_I", "aime_2024_II"):
                base = os.path.join(self.official_dir, subset)
                answers = pd.read_csv(os.path.join(base, "answers.csv"))[
                    "answer"].tolist()
                for i in range(1, 16):
                    with open(os.path.join(base, "problems",
                                           f"{i}.tex")) as f:
                        problem = f.read()
                    idx = 15 * (0 if subset.endswith("_I") else 1) + i - 1
                    out.append({"prompt": _TEMPLATE.format(problem=problem),
                                "answer": str(int(answers[i - 1])),
                                "meta": {"id": idx, "subset": subset,
                                         "problem": i}})
                    if len(out) >= min(n, 30):
                        return out
            return out[:n]
        out = []
        for i, row in enumerate(self.ds):
            if len(out) >= min(n, len(self.ds)):
                break
            out.append({"prompt": _TEMPLATE.format(problem=row["problem"]),
                        "answer": str(int(row["answer"])),
                        "meta": {"id": i}})
        return out

    @classmethod
    def score(cls, sample, generated_text: str):
        # paper judge (eval_aime.math_postprocess) never returns empty:
        # boxed -> 'final answer|answer is' phrase -> first sentence.
        # Our old boxed-only scorer left 50% of AIME preds empty
        # (greedy+16k truncation), scoring them as wrong (2026-11-16).
        boxes = _BOX_RE.findall(generated_text)
        pred_raw = boxes[-1] if boxes else ""
        if not pred_raw:
            for seg in generated_text.split("."):
                if _ANS_RE.search(seg.lower()):
                    pred_raw = seg
                    break
            else:
                pred_raw = generated_text.split(".")[0]
        nums = _NUM_RE.findall(pred_raw)
        # only a trailing ".0" comes off ("540.0" -> "540"). rstrip(".0") also
        # took real zeros ("540" -> "54") and scored a right answer wrong on
        # every integer ending in 0 (found 2026-12-12)
        pred = _DOT_ZERO_RE.sub("", nums[-1]) if nums else pred_raw
        try:                                   # fallback text may be
            pred = str(int(float(pred)))       # non-numeric (crashed the
        except (ValueError, TypeError):        # 2026-11-16 sampled runs)
            pass
        try:
            ok = int(pred) == int(sample["answer"])
        except ValueError:
            ok = False
        return {"pred": pred[:40], "correct": bool(ok),
                "extraction": "boxed" if boxes else "fallback"}
