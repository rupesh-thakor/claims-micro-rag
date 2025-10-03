from rag import answer


def test_retrieval_tat():
    ans, cites, _, _ = answer("What is the TAT for claim processing?", k=3)

    # should return at least one citation
    assert len(cites) >= 1
    assert "doc" in cites[0]
    assert "snippet" in cites[0]

    # answer or citation snippet should mention 7–10
    found = "7–10" in ans or any("7–10" in c["snippet"] for c in cites)
    assert found
