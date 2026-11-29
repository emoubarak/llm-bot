"""rank_members: "who is the most X" by meaning, as a share of each member's messages (2026-11-29)."""
import asyncio

from llmbot import meaning
from llmbot.store import KIND_TEXT, Store, StoredMessage


class FakeEmbedder:
    """Two dimensions: how religious a text is, and the rest."""
    model = "fake"

    def __init__(self):
        self.calls = 0

    async def embed(self, texts, *, query=False):
        self.calls += 1
        return [meaning._unit([1.0 if ("prière" in t or "musulman" in t) else 0.0, 0.3]) for t in texts]


def msg(ts, author, text):
    return StoredMessage("g", ts, author, author, KIND_TEXT, text)


def test_a_rate_not_a_count_and_embeddings_kept(tmp_path):
    store = Store(tmp_path / "db.sqlite3")
    # Big talks a lot and prays sometimes; Small talks little and prays often
    msgs = [msg(i, "Big", "la prière" if i % 20 == 0 else f"blabla {i}") for i in range(200)]
    msgs += [msg(1000 + i, "Small", "la prière" if i % 2 == 0 else f"autre {i}") for i in range(20)]
    msgs += [msg(2000, "Big", "[image: a man praying, prière]")]   # a description is not their words
    emb = FakeEmbedder()
    out = asyncio.run(meaning.rank(store, emb, msgs, {"Big": "Big", "Small": "Small"}, "musulman pratiquant"))
    lines = out.splitlines()
    assert lines[1].startswith("- Small: 10 of 20") and lines[2].startswith("- Big: 10 of 200")
    assert "mockery" in lines[0] and '"la prière"' in lines[1]
    before = emb.calls
    asyncio.run(meaning.rank(store, emb, msgs, {"Big": "Big", "Small": "Small"}, "gay"))
    assert emb.calls == before + 1   # only the trait: the messages were embedded once
    assert len(store.embeddings("g", "fake")) == 220


def test_gemma_prefixes():
    e = meaning.Embedder("http://x/v1", "embeddinggemma-2")
    assert e.gemma and e.url == "http://x/v1/embeddings"
