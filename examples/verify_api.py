"""Compare the installable package with the frozen paper implementation."""

import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import emobind
from reproduce import digest

FROZEN = Path(__file__).resolve().parents[1] / "reproduction"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, FROZEN / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_reports(scores, reference):
    for key in ("25", "3", "ll"):
        rows = scores[key + "reports__yes"].mean(axis=-1)
        emotion = scores[key + "reports__emotion"]
        if len(rows) != 384 or len(emotion) != len(rows):
            raise ValueError("missing report cases")
        for s, margins in zip(rows, emotion):
            want = reference.request(s, margins)["request"]
            got = emobind.request(s, margins)
            np.testing.assert_allclose(got, want, atol=1e-12, rtol=0)
        print(f"Reader {key} matched {len(rows)} report requests.")


def check_science(scores, source, reference):
    # The frozen openbook module expects a sibling script also named emobind.
    with patch.dict(sys.modules, {"emobind": reference}):
        study = load_module("frozen_openbook", "openbook.py")
    items, _ = study.build(source)
    with gzip.open(FROZEN / "openbook.json.gz") as f:
        meta = json.load(f)
    if study.uid(items) != meta["item_hash"]:
        raise ValueError("upstream question order differs from the recorded order")
    headings = [" ".join(s.split()) or "[empty]" for s in meta["topics"]]
    data = {k.split("__")[1]: scores[k] for k in scores.files if k.startswith("openbook__")}
    original = study.assign_and_request

    def compare(stems, threads, reader, **kwargs):
        result = emobind.select_question(stems, threads, reader, **kwargs)
        baseline = original(stems, threads, reader, **kwargs)
        np.testing.assert_equal(result.minority_thread, baseline["minority_thread"])
        np.testing.assert_equal(result.calls, baseline["calls"])
        if baseline["author"] is not None:
            np.testing.assert_allclose(
                result.author_votes, baseline["author"], atol=1e-10, rtol=0
            )
        np.testing.assert_allclose(
            result.probabilities, baseline["request"], atol=1e-10, rtol=0
        )
        return baseline

    with patch.object(study, "assign_and_request", compare):
        for key in ("25", "3"):
            study.check_unsigned(data, items, headings, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream", type=Path, help="OpenBookQA and ARC-Challenge parquet directory"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("the frozen checks require Python assertions")
    manifest = json.loads((FROZEN / "release_manifest.json").read_text())["files"]
    for file in ("scores.npz", "emobind.py", "openbook.py", "openbook.json.gz"):
        path = FROZEN / file
        if not path.is_file() or digest(path) != manifest[file]:
            parser.error("install the pinned data with python reproduce.py --download first")
    reference = load_module("frozen_emobind", "emobind.py")
    with np.load(FROZEN / "scores.npz", allow_pickle=False) as scores:
        check_reports(scores, reference)
        if args.upstream:
            check_science(scores, args.upstream, reference)


if __name__ == "__main__":
    main()
