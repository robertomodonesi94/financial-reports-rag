import numpy as np
import pytest

from finrag.chunking import chunk_pages, clean_text, make_chunks
from finrag.index import HashingEmbedder, VectorIndex
from finrag.retrieve import Retriever


def test_clean_text_undoes_hyphenation_and_whitespace():
    assert clean_text("operat-\ning  income\n rose") == "operating income rose"


def test_make_chunks_window_and_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = make_chunks("ACME_2022_10K", "T", text, size=40, overlap=10, page=7)
    assert [len(c.text.split()) for c in chunks] == [40, 40, 40]
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]
    assert chunks[1].id == "ACME_2022_10K#p7-1" and chunks[1].page == 7
    assert chunks[-1].text.split()[-1] == "w99"


def test_make_chunks_edge_cases():
    assert make_chunks("D", "T", "   ", 10, 2) == []
    assert len(make_chunks("D", "T", "one two three", 10, 2)) == 1
    with pytest.raises(ValueError):
        make_chunks("D", "T", "a b c", 5, 5)


def test_chunk_pages_keeps_page_numbers_and_skips_empty_pages():
    chunks = chunk_pages("D", "T", ["first page text", "  ", "third page " * 30], size=20, overlap=5)
    assert chunks[0].page == 0 and {c.page for c in chunks[1:]} == {2}
    assert all(c.doc_id == "D" for c in chunks)


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.encode(["capital expenditure"]), e.encode(["capital expenditure"])
    assert np.allclose(a, b)
    assert pytest.approx(float(np.linalg.norm(a[0])), rel=1e-5) == 1.0
    assert np.allclose(e.encode([""]), 0)


def test_index_search_ranks_relevant_chunk_first(index, embedder):
    q = embedder.encode(["purchases of property plant and equipment capital expenditure"])[0]
    top = index.search(q, 3)
    best = index.chunks[top[0][0]]
    assert (best.doc_id, best.page) == ("ACME_2022_10K", 1)
    assert top[0][1] >= top[1][1] >= top[2][1]


def test_index_search_with_mask(index, embedder):
    q = embedder.encode(["capital expenditure"])[0]
    mask = np.array([c.doc_id == "BETA_2023_10K" for c in index.chunks])
    hits = index.search(q, 10, mask=mask)
    assert hits and all(index.chunks[i].doc_id == "BETA_2023_10K" for i, _ in hits)
    assert index.search(q, 3, mask=np.zeros(len(index.chunks), dtype=bool)) == []


def test_index_save_load_roundtrip(index, tmp_path):
    index.save(tmp_path / "idx")
    loaded = VectorIndex.load(tmp_path / "idx")
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert [c.page for c in loaded.chunks] == [c.page for c in index.chunks]
    assert np.allclose(loaded.matrix, index.matrix)
    assert loaded.embedder_name == "hashing"


def test_retriever_rejects_mismatched_embedder(index):
    class Other:
        name, dim = "other", 8

        def encode(self, texts):
            return np.zeros((len(texts), 8), dtype=np.float32)

    with pytest.raises(ValueError):
        Retriever(index, Other())


def test_page_rows_rebuilds_table_rows_from_word_positions():
    from finrag.financebench import page_rows
    words = [  # x0, y0, x1, y1, text: cells come one per line in plain extraction
        (300, 100, 330, 110, "2020"), (380, 100, 410, 110, "2019"), (50, 100, 120, 110, "As"), (125, 100, 140, 110, "of"),
        (50, 120, 110, 130, "Trade"), (115, 120, 190, 130, "receivables,"), (195, 120, 220, 130, "net"),
        (300, 121, 340, 131, "1,615.9"), (380, 121, 420, 131, "1,864.3"),
    ]
    assert page_rows(words) == "As of 2020 2019\nTrade receivables, net 1,615.9 1,864.3"


def test_chunks_keep_lines_and_repeat_the_page_header():
    from finrag.chunking import page_header
    lines = ["Table of Contents", "Consolidated Balance Sheet", "As of June 30, 2020 2019"] + [f"Item {i} {i}.0 {i}.5" for i in range(80)]
    text = "\n".join(lines)
    header = page_header(lines)
    assert header == "Consolidated Balance Sheet | As of June 30, 2020 2019"
    chunks = make_chunks("D", "T", text, size=60, overlap=10, header=header)
    assert len(chunks) > 1 and "\nItem 1 1.0 1.5\n" in chunks[0].text
    assert chunks[1].text.startswith("[Consolidated Balance Sheet | As of June 30, 2020 2019]\n")
    assert not chunks[0].text.startswith("[")
