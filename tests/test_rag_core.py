"""Unit tests for rag_core. They use fake embeddings, so Ollama is not needed."""
import json
import logging

import numpy as np
import pytest
from pypdf import PdfWriter

import rag_core

STEP = rag_core.CHUNK_WORDS - rag_core.OVERLAP


def words(n):
    return " ".join(f"w{i}" for i in range(n))


def make_pdf(path, page_texts):
    """Write a minimal PDF with one line of text per page ("" gives a blank page)."""
    count = len(page_texts)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(page_texts):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    data = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    data += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    data += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(data)


def fake_embed(texts):
    """Two-dimensional stand-in: counts of the words "cat" and "dog"."""
    return np.array([[t.split().count("cat"), t.split().count("dog")] for t in texts], dtype=float)


# Chunking

@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_chunk_text_without_words_gives_nothing(text):
    assert rag_core.chunk_text(text) == []


def test_chunk_text_normalises_whitespace():
    assert rag_core.chunk_text(" one\n\ntwo\tthree ") == ["one two three"]


@pytest.mark.parametrize("count, expected_chunks", [
    (1, 1),
    (rag_core.CHUNK_WORDS, 1),
    (rag_core.CHUNK_WORDS + 1, 2),
    (rag_core.CHUNK_WORDS + STEP, 2),
    (rag_core.CHUNK_WORDS + STEP + 1, 3),
])
def test_chunk_text_boundaries(count, expected_chunks):
    assert len(rag_core.chunk_text(words(count))) == expected_chunks


def test_chunks_overlap_and_cover_every_word():
    chunks = [c.split() for c in rag_core.chunk_text(words(1000))]
    for left, right in zip(chunks, chunks[1:]):
        assert left[-rag_core.OVERLAP:] == right[:rag_core.OVERLAP]
    rebuilt = chunks[0] + [w for c in chunks[1:] for w in c[rag_core.OVERLAP:]]
    assert rebuilt == words(1000).split()


# Labels

def test_label_with_and_without_page():
    assert rag_core.label({"source": "a.pdf", "page": 2, "chunk": 3}) == "a.pdf p.2 #3"
    assert rag_core.label({"source": "a.md", "page": None, "chunk": 1}) == "a.md #1"


# File loading

def test_load_chunks_reads_supported_files_including_subfolders(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "sub" / "b.MD").write_text("beta", encoding="utf-8")
    (tmp_path / "c.csv").write_text("ignored", encoding="utf-8")

    items = rag_core.load_chunks(str(tmp_path))

    assert [(i["source"].replace("\\", "/"), i["text"]) for i in items] == [
        ("a.txt", "alpha"),
        ("sub/b.MD", "beta"),
    ]


def test_load_chunks_ignores_invalid_utf8_bytes(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"good \xff\xfe text")

    assert rag_core.load_chunks(str(tmp_path))[0]["text"] == "good text"


def test_pdf_pages_keep_numbers_and_chunks_count_across_pages(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["first page", "", "third page"])

    items = rag_core.load_chunks(str(tmp_path))

    assert [(i["page"], i["chunk"], i["text"]) for i in items] == [
        (1, 1, "first page"),
        (3, 2, "third page"),
    ]


def test_empty_file_is_skipped_with_warning(tmp_path, caplog):
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")

    assert rag_core.load_chunks(str(tmp_path)) == []
    assert "empty.txt has no extractable text" in caplog.text


def test_pdf_without_text_is_skipped_with_warning(tmp_path, caplog):
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.write(str(tmp_path / "scan.pdf"))

    assert rag_core.load_chunks(str(tmp_path)) == []
    assert "scan.pdf has no extractable text" in caplog.text


def test_corrupt_pdf_is_skipped_and_other_files_still_load(tmp_path, caplog):
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    (tmp_path / "good.txt").write_text("hello", encoding="utf-8")

    items = rag_core.load_chunks(str(tmp_path))

    assert [i["source"] for i in items] == ["good.txt"]
    assert "could not read bad.pdf" in caplog.text


# Index

def test_build_index_batches_and_saves(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    total = rag_core.BATCH + 1
    for n in range(total):
        (docs / f"{n:02d}.txt").write_text("cat", encoding="utf-8")
    index = tmp_path / "index.json"
    batch_sizes = []

    def recording_embed(texts):
        batch_sizes.append(len(texts))
        return fake_embed(texts)

    items, vectors = rag_core.build_index(str(docs), str(index), recording_embed)

    assert batch_sizes == [rag_core.BATCH, 1]
    assert len(items) == total
    assert vectors.shape == (total, 2)
    assert json.loads(index.read_text(encoding="utf-8"))["items"] == items


def test_load_index_reuses_saved_index_unless_rebuild(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("cat", encoding="utf-8")
    index = str(tmp_path / "index.json")
    rag_core.load_index(str(docs), index, embed_fn=fake_embed)
    (docs / "b.txt").write_text("dog", encoding="utf-8")

    reused, _ = rag_core.load_index(str(docs), index, embed_fn=fake_embed)
    rebuilt, _ = rag_core.load_index(str(docs), index, rebuild=True, embed_fn=fake_embed)

    assert [i["source"] for i in reused] == ["a.txt"]
    assert [i["source"] for i in rebuilt] == ["a.txt", "b.txt"]


@pytest.mark.parametrize("folder", ["", "missing"])
def test_build_index_raises_when_there_is_nothing_to_index(tmp_path, folder):
    index = tmp_path / "index.json"

    with pytest.raises(rag_core.NoContentError):
        rag_core.build_index(str(tmp_path / folder), str(index), fake_embed)
    assert not index.exists()


# Retrieval

ITEMS = [{"source": name, "page": None, "chunk": 1, "text": name} for name in ("cat", "dog", "both")]
VECTORS = np.array([[10.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def test_retrieve_ranks_by_cosine_similarity_not_vector_length():
    hits = rag_core.retrieve("dog", ITEMS, VECTORS, embed_fn=fake_embed)

    assert [item["source"] for item, _ in hits] == ["dog", "both", "cat"]
    assert [score for _, score in hits] == pytest.approx([1.0, 2 ** -0.5, 0.0])


def test_retrieve_limits_to_top_k():
    hits = rag_core.retrieve("cat", ITEMS, VECTORS, top_k=1, embed_fn=fake_embed)

    assert [item["source"] for item, _ in hits] == ["cat"]


def test_retrieve_handles_zero_query_vector():
    hits = rag_core.retrieve("fish", ITEMS, VECTORS, embed_fn=fake_embed)

    assert [score for _, score in hits] == [0.0, 0.0, 0.0]


# Prompt

def test_build_messages_includes_labelled_context_and_question():
    item = {"source": "a.pdf", "page": 2, "chunk": 3, "text": "the sky is blue"}

    system, user = rag_core.build_messages("What colour?", [(item, 0.9)])

    assert system["content"] == rag_core.SYSTEM_PROMPT
    assert user["content"] == "Context:\n[a.pdf p.2 #3]\nthe sky is blue\n\nQuestion: What colour?"
