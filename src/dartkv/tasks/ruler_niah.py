"""RULER-NIAH task (NVIDIA RULER [34], as used by the OSCAR paper).

Data: data/ruler/data/{length}-00000-of-00001.parquet (xiaoyuanliu/ruler-niah
on HuggingFace; 80 samples per length, 8 NIAH subtasks x 10).

RULER_OFFICIAL=<dir> (2026-11-27): the data made here with NVIDIA/RULER's own
generator (external/ruler_official, scripts/data/prepare.py) instead: <dir> is
the directory of one tokenizer tag (data/ruler_official/llama31_8b or
qwen3_4b_thinking), holding <length>/<subtask>/validation.jsonl with 100
items each; samples(n) takes the first n / 8 of every subtask (n = 80: ten
each, as in the other set), the subtasks in the order of RULER's yaml.
Schema: index, input (haystack + question), outputs (answer strings),
answer_prefix (continuation prompt), task_name, length.

Scoring. The RULER rule is a substring match of any reference answer in the
generation. With a thinking model that rule is too permissive: the model
writes the needle inside `<think>`, so a generation that is still thinking
at the length cap is counted as correct (2026-11-23: 22 of the 80 "correct"
2-bit samples at 32k were unfinished). We therefore report two numbers:

  correct       strict: every reference must appear AFTER the closing
                `</think>`; an unfinished think block counts as wrong
  partial       fraction of references found after </think> (RULER's own
                scoring for multi-answer items; equals `correct` when
                there is a single reference)
  correct_loose the RULER substring rule over the whole generation
  finished      the think block was closed before the length cap (always
                True for a non-thinking model)

RULER_TASKS=<list> (2026-11-27): the other families of RULER, read under
RULER_OFFICIAL as the NIAH subtasks are: <list> is a comma list of family
names (vt, cwe, fwe, qa) or of task names (qa_1, qa_2); the default is niah,
the eight subtasks above. The files are <dir>/<length>/<task>/validation.jsonl
from the same generator. An item carries the scoring rule of its family, as in
RULER's own evaluation (scripts/eval/synthetic/constants.py):

  niah, vt, cwe, fwe   string_match_all: every reference must be found
  qa_1, qa_2           string_match_part: one reference is enough

The match is RULER's, a substring test without regard to case (2026-11-27;
NIAH's references are digits and hex digits, so its numbers do not move).
"""
from __future__ import annotations

import os
import re

import pandas as pd

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_CLOSE, _OPEN = "</think>", "<think>"
# RULER's needle sentence; it ends at the first full stop (keys, numbers
# and uuids hold none)
_NEEDLE = re.compile(r"One of the special magic[^.\n]*\.")
# the NIAH subtasks in the order of RULER's synthetic.yaml
_SUBTASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
             "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery")
# RULER's task families: the scoring rule and the tasks each one names
_FAMILIES = {
    "niah": ("all", _SUBTASKS),
    "vt": ("all", ("vt",)),
    "cwe": ("all", ("cwe",)),
    "fwe": ("all", ("fwe",)),
    "qa": ("any", ("qa_1", "qa_2")),
}


def _tasks_of(spec: str):
    """[(task, rule)] for a comma list of family names or of task names."""
    out = []
    for name in filter(None, (x.strip() for x in spec.split(","))):
        if name in _FAMILIES:
            rule, names = _FAMILIES[name]
        else:
            rule = next((r for r, ns in _FAMILIES.values() if name in ns), None)
            names = (name,)
            if rule is None:
                raise ValueError(f"RULER_TASKS: {name!r} is neither one of "
                                 f"{sorted(_FAMILIES)} nor a task of theirs")
        out += [(t, rule) for t in names]
    return out


def split_think(gen: str, forced_think: bool):
    """Return (answer_region, finished) for a thinking-style generation."""
    if _CLOSE in gen:
        return gen.rsplit(_CLOSE, 1)[1], True
    if forced_think or _OPEN in gen:
        return "", False
    return gen, True


class RulerNiahTask:
    name = "ruler_niah"

    def __init__(self, length: int = 32768, path: str = "data/ruler/data"):
        self.length = int(length)
        self.official = os.environ.get("RULER_OFFICIAL", "")   # see the module docstring
        self.tasks = _tasks_of(os.environ.get("RULER_TASKS", "niah"))
        if self.official:
            self.rows = self._read_official(self.official)
            return
        f = os.path.join(path, f"{self.length}-00000-of-00001.parquet")
        if not os.path.exists(f):
            raise FileNotFoundError(
                f"{f} missing; download xiaoyuanliu/ruler-niah parquet first")
        self.rows = pd.read_parquet(f)

    def _read_official(self, root: str):
        """The generator's jsonl files, in the parquet's columns."""
        import json
        frames = []
        for s, (task, rule) in enumerate(self.tasks):
            f = os.path.join(root, str(self.length), task, "validation.jsonl")
            if not os.path.exists(f):
                raise FileNotFoundError(f"{f} missing: generate it with RULER's "
                                        "scripts/data/prepare.py (see docs, section 13)")
            with open(f) as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            for i, r in enumerate(rows):
                frames.append({"index": 1000 * s + i, "input": r["input"],
                               "outputs": [str(x) for x in r["outputs"]],
                               "answer_prefix": r.get("answer_prefix", ""),
                               "task_name": task, "rule": rule, "length": r.get("length"),
                               "token_position_answer": r.get("token_position_answer")})
        return pd.DataFrame(frames)

    def samples(self, n: int):
        rows = self.rows
        if self.official:
            # 100 items per task: the first n / (number of tasks) of every one, taken in turn
            per = -(-n // len(self.tasks))
            parts = [list(rows.index[rows["task_name"] == t])[:per] for t, _ in self.tasks]
            take = [x for k in range(per) for x in (p[k] for p in parts if k < len(p))]
            rows = rows.loc[take[:n]]
        out = []
        for i, (_, r) in enumerate(rows.iterrows()):
            if i >= n:
                break
            prompt = str(r["input"]) + str(r["answer_prefix"])
            outs = [str(x) for x in r["outputs"]]
            out.append({"prompt": prompt, "answer": outs[0],
                        "meta": {"id": int(r["index"]),
                                 "task": str(r["task_name"]),
                                 "rule": str(r.get("rule") or "all"),
                                 "length": self.length,
                                 "outputs": outs}})
        return out

    @staticmethod
    def needle_spans(text: str, answers: list[str], mode: str) -> list[tuple]:
        """Character spans of the needle sentences to protect.

        mode "target": the needles holding a reference answer (the ones the
        model has to read). mode "all": every needle, the distractors
        included, i.e. also the ones whose keys compete with the target's.
        """
        spans = []
        for m in _NEEDLE.finditer(text):
            sent = m.group(0)
            if mode == "all" or any(o and o in sent for o in answers):
                spans.append(m.span())
        return spans

    def protect_spans(self, sample, text: str, mode: str) -> list[tuple]:
        outs = sample["meta"].get("outputs") or [sample["answer"]]
        return self.needle_spans(text, outs, mode)

    @classmethod
    def score(cls, sample, generated_text: str):
        outs = sample["meta"].get("outputs") or [sample["answer"]]
        # run_task stamps the tail of the templated prompt so we know whether
        # the model was launched inside an open <think> block
        forced = str(sample.get("_prompt_tail", "")).rstrip().endswith(_OPEN)
        ans, finished = split_think(generated_text, forced)
        # RULER's match is a substring test without regard to case. Its
        # multi-answer items are scored by the fraction of references present;
        # we do the same (an any-hit rule counted 3 partially-answered Qwen3
        # items as correct on 2026-11-23). The QA tasks take one reference.
        n = len(outs)
        low, ans_low = generated_text.lower(), ans.lower()
        hits = sum(1 for o in outs if o and o.lower() in ans_low)
        loose_hits = sum(1 for o in outs if o and o.lower() in low)
        hit = next((o for o in outs if o and o.lower() in ans_low), None)
        if sample["meta"].get("rule") == "any":
            right, right_loose = hits > 0, loose_hits > 0
        else:
            right, right_loose = hits == n, loose_hits == n
        nums = _NUM_RE.findall(ans)
        return {"pred": hit or (nums[-1] if nums else None),
                "correct": right,
                "correct_loose": right_loose,
                "partial": hits / n,
                "partial_loose": loose_hits / n,
                "finished": bool(finished)}
