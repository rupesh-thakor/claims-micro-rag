# test_rag.py
# quick smoke test for retrieval

from rag import answer


def test_tat_claims():
    ans, cites, _, _ = answer("What is the TAT for claim processing?", k=3)

    # must give us something back
    assert cites and "doc" in cites[0] and "snippet" in cites[0]

    # answer or snippet should mention 7–10 days
    assert ("7–10" in ans) or any("7–10" in c["snippet"] for c in cites)
