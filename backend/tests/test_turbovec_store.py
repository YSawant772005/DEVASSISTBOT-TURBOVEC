"""TurboVec IdMapIndex integration — upgrade-specific behaviour.

Covers what the FAISS replacement must guarantee: the index type and its
configuration (384-dim, bit_width=4), multi-document uploads without losing
previously indexed chunks, and filename filtering via TurboVec's allowlist.
"""

from __future__ import annotations

import numpy as np
from turbovec import IdMapIndex

from app.services.vector_store import BIT_WIDTH, VectorStore, _index_dimension


def _unit(*values: float) -> np.ndarray:
    vector = np.asarray(values, dtype="float32")
    return (vector / np.linalg.norm(vector)).astype("float32")


def test_default_store_is_turbovec_idmapindex_384_dim_4_bit():
    store = VectorStore()

    assert store.dimension == 384
    assert store.bit_width == BIT_WIDTH == 4
    assert isinstance(store._index, IdMapIndex)  # noqa: SLF001
    assert store._index.dim == 384  # noqa: SLF001
    assert store._index.bit_width == 4  # noqa: SLF001


def test_index_dimension_honours_turbovec_multiple_of_8_rule():
    # Production dimension passes through unchanged; test dimensions round up
    # and are zero-padded, which leaves inner products untouched.
    assert _index_dimension(384) == 384
    assert _index_dimension(4) == 8
    assert _index_dimension(9) == 16

    store = VectorStore(dimension=4)
    assert store._index_dim == 8  # noqa: SLF001
    assert store._index.dim == 8  # noqa: SLF001


def test_second_upload_does_not_erase_first_document():
    """The guide's rebuild-from-pending sample would fail this: all documents
    indexed earlier must remain searchable after another upload."""
    store = VectorStore(dimension=8)
    first_vectors = np.vstack([_unit(1, 0, 0, 0, 0, 0, 0, 0), _unit(0, 1, 0, 0, 0, 0, 0, 0)])
    second_vectors = np.vstack([_unit(0, 0, 1, 0, 0, 0, 0, 0), _unit(0, 0, 0, 1, 0, 0, 0, 0)])

    store.add_document(
        filename="first.md",
        extension=".md",
        size_bytes=10,
        chunks=["first alpha", "first beta"],
        vectors=first_vectors,
    )
    store.add_document(
        filename="second.md",
        extension=".md",
        size_bytes=10,
        chunks=["second gamma", "second delta"],
        vectors=second_vectors,
    )

    assert store.size == 4
    assert {doc.filename for doc in store.documents()} == {"first.md", "second.md"}

    # A query matching the *first* document still ranks it first after the
    # second document was indexed.
    hits = store.search(first_vectors[0], top_k=3)
    assert hits
    assert hits[0].record.filename == "first.md"
    assert hits[0].record.text == "first alpha"

    # And every chunk from both documents is retrievable with a wide top_k.
    all_hits = store.search(first_vectors[0], top_k=10)
    assert {hit.record.filename for hit in all_hits} == {"first.md", "second.md"}


def test_filename_filter_uses_allowlist_and_restricts_results():
    store = VectorStore(dimension=8)
    shared = np.vstack([_unit(1, 0, 0, 0, 0, 0, 0, 0), _unit(0, 1, 0, 0, 0, 0, 0, 0)])
    store.add_document(
        filename="alpha.md",
        extension=".md",
        size_bytes=10,
        chunks=["alpha one", "alpha two"],
        vectors=shared,
    )
    store.add_document(
        filename="beta.md",
        extension=".md",
        size_bytes=10,
        chunks=["beta one", "beta two"],
        vectors=shared,
    )

    filtered = store.search(shared[0], top_k=3, filename_filter="beta.md")
    assert filtered
    assert all(hit.record.filename == "beta.md" for hit in filtered)

    # A file that was never indexed yields no hits instead of raising.
    assert store.search(shared[0], top_k=3, filename_filter="missing.md") == []

    # Without the filter, both files remain eligible.
    unfiltered = store.search(shared[0], top_k=4)
    assert {hit.record.filename for hit in unfiltered} == {"alpha.md", "beta.md"}


def test_delete_document_removes_only_its_chunks_from_the_index():
    store = VectorStore(dimension=8)
    first_vectors = np.vstack([_unit(1, 0, 0, 0, 0, 0, 0, 0), _unit(0, 1, 0, 0, 0, 0, 0, 0)])
    second_vectors = np.vstack([_unit(0, 0, 1, 0, 0, 0, 0, 0)])
    first = store.add_document(
        filename="gone.md",
        extension=".md",
        size_bytes=10,
        chunks=["gone one", "gone two"],
        vectors=first_vectors,
    )
    store.add_document(
        filename="kept.md",
        extension=".md",
        size_bytes=10,
        chunks=["kept one"],
        vectors=second_vectors,
    )

    assert store.remove_document(first) == 2
    assert store.size == 1

    # The deleted chunks are gone from the index; the survivor is untouched.
    hits = store.search(second_vectors[0], top_k=3)
    assert [hit.record.text for hit in hits] == ["kept one"]
    assert store.search(first_vectors[0], top_k=3)[0].record.filename == "kept.md"


def test_upload_endpoint_indexes_multiple_documents(client):
    """End-to-end: two uploads through the API both stay indexed."""
    from app.services.vector_store import get_vector_store

    first = client.post(
        "/upload",
        files={"file": ("notes.md", b"# Notes\npython lists comprehensions", "text/markdown")},
    )
    second = client.post(
        "/upload",
        files={"file": ("guide.md", b"# Guide\ngit rebase versus merge", "text/markdown")},
    )
    assert first.status_code == 200
    assert second.status_code == 200

    listing = client.get("/documents").json()
    assert listing["total_documents"] == 2

    store = get_vector_store()
    assert store.size == (
        first.json()["chunks_processed"] + second.json()["chunks_processed"]
    )
    assert {doc.filename for doc in store.documents()} == {"notes.md", "guide.md"}
