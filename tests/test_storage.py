"""Tests for SQLite/Turso storage, cutoff isolation, embeddings, and hybrid search."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.storage import (
    Storage,
    _TursoHTTPBackend,
    cosine_similarity,
    decode_embedding,
    encode_embedding,
)


class StorageTests(unittest.TestCase):
    def test_save_deduplication_and_cutoff_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nested" / "bot.db"
            storage = Storage(db_path)
            self.assertEqual(storage.backend_name, "SQLite (local)")

            self.assertTrue(
                storage.save_post(-100123, 10, "2026-11-21T10:00:00+02:00", "First news", "https://t.me/c/123/10")
            )
            self.assertFalse(
                storage.save_post(-100123, 10, "2026-11-21T10:00:00+02:00", "First news duplicate")
            )
            self.assertTrue(
                storage.save_post(-100123, 11, "2026-11-21T10:05:00+02:00", "Second news")
            )
            self.assertTrue(
                storage.save_post(-100999, 1, "2026-11-21T10:06:00+02:00", "Other channel")
            )

            pending = storage.get_unsummarized_posts(-100123)
            self.assertEqual([p.message_id for p in pending], [10, 11])
            self.assertEqual(storage.count_unsummarized_posts(-100123), 2)

            summary_id = storage.record_summary_and_mark_posts(
                post_ids=[p.id for p in pending],
                content="<b>Digest #1</b>",
                trigger_type="scheduled",
                first_message_id=10,
                last_message_id=11,
            )
            self.assertGreater(summary_id, 0)
            self.assertEqual(storage.count_unsummarized_posts(-100123), 0)
            self.assertEqual(storage.get_unsummarized_posts(-100123), [])

            self.assertTrue(
                storage.save_post(-100123, 12, "2026-11-21T12:10:00+02:00", "Third news")
            )
            after_cutoff = storage.get_unsummarized_posts(-100123)
            self.assertEqual([p.message_id for p in after_cutoff], [12])

            last_summary = storage.get_last_summary()
            self.assertIsNotNone(last_summary)
            assert last_summary is not None
            self.assertEqual(last_summary["post_count"], 2)
            self.assertEqual(last_summary["last_message_id"], 11)
            self.assertEqual(last_summary["trigger_type"], "scheduled")

    def test_update_unsummarized_and_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = Storage(Path(tmpdir) / "bot.db")
            storage.save_post(-100555, 1, "2026-11-21T08:00:00+02:00", "Draft")
            storage.save_post_embedding(-100555, 1, [1.0, 0.0, 0.0])
            self.assertEqual(storage.count_embedded_posts(-100555), 1)

            # Updating text should reset embedding so it gets re-indexed.
            self.assertTrue(storage.update_unsummarized_post(-100555, 1, "Updated draft"))
            self.assertEqual(storage.count_embedded_posts(-100555), 0)

            pending = storage.get_unsummarized_posts(-100555)
            self.assertEqual(pending[0].text, "Updated draft")

            skipped = storage.mark_all_pending_as_skipped(-100555)
            self.assertEqual(skipped, 1)
            self.assertEqual(storage.count_unsummarized_posts(-100555), 0)
            self.assertFalse(storage.update_unsummarized_post(-100555, 1, "Late edit"))

    def test_embeddings_roundtrip_and_hybrid_search(self) -> None:
        vec = [0.25, -0.5, 0.75, 0.125]
        decoded = decode_embedding(encode_embedding(vec))
        self.assertEqual(len(decoded), len(vec))
        self.assertAlmostEqual(cosine_similarity(vec, decoded), 1.0, places=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            storage = Storage(Path(tmpdir) / "bot.db")
            storage.save_post(-100777, 1, "2026-11-21T09:00:00+02:00", "Stripe B2B billing API guide")
            storage.save_post(-100777, 2, "2026-11-21T10:00:00+02:00", "Terminal chess game in Rust")

            self.assertEqual(len(storage.get_unembedded_posts(-100777)), 2)
            storage.save_post_embedding(-100777, 1, [0.95, 0.05, 0.0])
            storage.save_post_embedding(-100777, 2, [0.0, 0.1, 0.99])

            self.assertEqual(storage.count_total_posts(-100777), 2)
            self.assertEqual(storage.count_embedded_posts(-100777), 2)

            results = storage.search_posts(
                query_text="billing B2B Stripe",
                query_embedding=[0.96, 0.04, 0.0],
                chat_id=-100777,
                top_k=5,
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0][0].message_id, 1)

    def test_turso_http_backend_encodes_and_decodes(self) -> None:
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {
                    "type": "ok",
                    "response": {
                        "type": "execute",
                        "result": {
                            "cols": [
                                {"name": "id", "decltype": "INTEGER"},
                                {"name": "text", "decltype": "TEXT"},
                            ],
                            "rows": [
                                [
                                    {"type": "integer", "value": "7"},
                                    {"type": "text", "value": "Hello Turso"},
                                ]
                            ],
                            "affected_row_count": 1,
                            "last_insert_rowid": "7",
                        },
                    },
                }
            ]
        }
        mock_session.post.return_value = mock_response

        backend = _TursoHTTPBackend(
            database_url="libsql://demo-db-user.turso.io",
            auth_token="secret-token",
            session=mock_session,
        )
        self.assertEqual(backend.pipeline_url, "https://demo-db-user.turso.io/v2/pipeline")

        result = backend.execute("SELECT id, text FROM posts WHERE id = ?", (7,))
        self.assertEqual(result.rows, [{"id": 7, "text": "Hello Turso"}])
        self.assertEqual(result.lastrowid, 7)
        self.assertEqual(result.rowcount, 1)

        _, kwargs = mock_session.post.call_args
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer secret-token")
        self.assertEqual(
            kwargs["json"]["requests"][0]["stmt"]["args"],
            [{"type": "integer", "value": "7"}],
        )


if __name__ == "__main__":
    unittest.main()
