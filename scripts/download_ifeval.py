"""Download IFEval input data (google/IFEval) + wikitext via HF mirror."""
raise SystemExit("obsolete: nothing is downloaded from Hugging Face here. Datasets and models are "
                 "fetched from ModelScope and put on disk by hand.")

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never Hugging Face: local files only, or ModelScope by hand

from huggingface_hub import hf_hub_download  # noqa: E402

p = hf_hub_download(repo_id="google/IFEval", filename="ifeval_input_data.jsonl",
                    repo_type="dataset")
print("ifeval:", p)
with open(p) as f:
    lines = f.readlines()
print("samples:", len(lines))
print("first:", lines[:1])
