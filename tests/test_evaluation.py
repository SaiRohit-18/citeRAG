from pathlib import Path

from citerag.evaluation import EvalItem, judge_answer, load_eval_set, retrieval_metrics
from citerag.ingest.loaders import load_directory
from citerag.models import Chunk, ScoredChunk
from tests.conftest import SAMPLE_DIR, FakeLLM

EVAL_SET = Path(__file__).resolve().parent.parent / "eval" / "eval_set.jsonl"


def test_every_eval_question_has_its_evidence_in_the_corpus():
    """Guards against a broken eval set: each evidence phrase must exist in its source file."""
    docs = {d.source: d.text.lower() for d in load_directory(SAMPLE_DIR)}
    items = load_eval_set(EVAL_SET)
    assert len(items) >= 20
    for item in items:
        assert any(item.evidence.lower() in docs[s] for s in item.relevant_sources), item.question


def _sc(source, text):
    return ScoredChunk(chunk=Chunk(id=text, text=text, source=source), score=1.0)


def test_retrieval_metrics():
    items = [
        EvalItem("q1", "", ["a.md"], "alpha"),
        EvalItem("q2", "", ["b.md"], "beta"),
        EvalItem("q3", "", ["c.md"], None),
    ]
    results = [
        [_sc("a.md", "alpha here"), _sc("x.md", "noise")],  # hit at rank 1
        [_sc("x.md", "noise"), _sc("b.md", "beta here")],  # hit at rank 2
        [_sc("x.md", "noise")],  # miss
    ]
    m = retrieval_metrics(results, items)
    assert m["hit@1"] == 1 / 3
    assert m["hit@k"] == 2 / 3
    assert abs(m["mrr"] - (1 + 0.5 + 0) / 3) < 1e-9


def test_right_file_but_wrong_chunk_is_not_a_hit():
    items = [EvalItem("q", "", ["a.md"], "alpha")]
    assert retrieval_metrics([[_sc("a.md", "unrelated section")]], items)["hit@k"] == 0


def test_judge_parses_json_and_handles_garbage():
    ok = judge_answer(FakeLLM('Sure! {"faithfulness": 5, "correctness": 4, "reason": "fine"}'), "q", [], "r", "a")
    assert ok["faithfulness"] == 5 and ok["correctness"] == 4
    bad = judge_answer(FakeLLM("no json here"), "q", [], "r", "a")
    assert bad["faithfulness"] != bad["faithfulness"]  # NaN
