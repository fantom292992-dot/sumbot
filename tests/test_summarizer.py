"""Tests for Map-Reduce summarization, embeddings, and Q&A."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.storage import StoredPost
from src.summarizer import GeminiSummarizer, build_user_prompt


class _FakeModels:
    def __init__(
        self,
        generate_outcomes: list[object] | None = None,
        embed_outcomes: list[object] | None = None,
    ) -> None:
        self._generate_outcomes = list(generate_outcomes or [])
        self._embed_outcomes = list(embed_outcomes or [])
        self.generate_calls = 0
        self.embed_calls = 0

    def generate_content(self, **kwargs: object) -> object:
        self.generate_calls += 1
        outcome = self._generate_outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def embed_content(self, **kwargs: object) -> object:
        self.embed_calls += 1
        outcome = self._embed_outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeClient:
    def __init__(
        self,
        generate_outcomes: list[object] | None = None,
        embed_outcomes: list[object] | None = None,
    ) -> None:
        self.models = _FakeModels(generate_outcomes, embed_outcomes)


def _make_posts(count: int) -> list[StoredPost]:
    return [
        StoredPost(
            id=i,
            chat_id=-100123,
            message_id=i,
            posted_at="2026-11-21T09:00:00+02:00",
            text=f"Sample post #{i} about B2B SaaS tool",
            message_link=f"https://t.me/c/123/{i}",
        )
        for i in range(1, count + 1)
    ]


class SummarizerTests(unittest.IsolatedAsyncioTestCase):
    def test_build_user_prompt_includes_metadata_and_text(self) -> None:
        posts = _make_posts(1)
        prompt = build_user_prompt(posts)
        self.assertIn("msg_id=1", prompt)
        self.assertIn("https://t.me/c/123/1", prompt)
        self.assertIn("Sample post #1", prompt)

    async def test_summarize_retries_transient_error(self) -> None:
        fake_client = _FakeClient(
            generate_outcomes=[
                RuntimeError("Temporary 503"),
                SimpleNamespace(text="<b>#1. Test Insight</b>"),
            ]
        )
        summarizer = GeminiSummarizer(api_key="test-key", batch_size=20, client=fake_client)

        with patch("src.summarizer.asyncio.sleep", new_callable=AsyncMock) as sleep_mock:
            result = await summarizer.summarize(_make_posts(1))

        self.assertEqual(result, "<b>#1. Test Insight</b>")
        self.assertEqual(fake_client.models.generate_calls, 2)
        sleep_mock.assert_awaited_once_with(2.0)

    async def test_summarize_uses_map_reduce_for_large_batches(self) -> None:
        # 12 posts with batch_size=5 -> 3 Map calls + 1 Reduce call = 4 calls total.
        fake_client = _FakeClient(
            generate_outcomes=[
                SimpleNamespace(text="Map batch 1"),
                SimpleNamespace(text="Map batch 2"),
                SimpleNamespace(text="Map batch 3"),
                SimpleNamespace(text="<b>Final Reduced Digest</b>"),
            ]
        )
        summarizer = GeminiSummarizer(api_key="test-key", batch_size=5, client=fake_client)

        with patch("src.summarizer.asyncio.sleep", new_callable=AsyncMock):
            result = await summarizer.summarize(_make_posts(12))

        self.assertEqual(result, "<b>Final Reduced Digest</b>")
        self.assertEqual(fake_client.models.generate_calls, 4)

    async def test_summarize_raises_on_empty_response_after_retries(self) -> None:
        fake_client = _FakeClient(
            generate_outcomes=[
                SimpleNamespace(text="   "),
                SimpleNamespace(text=""),
                SimpleNamespace(text=None),
            ]
        )
        summarizer = GeminiSummarizer(api_key="test-key", client=fake_client)

        with patch("src.summarizer.asyncio.sleep", new_callable=AsyncMock):
            with self.assertRaises(RuntimeError):
                await summarizer.summarize(_make_posts(1))
        self.assertEqual(fake_client.models.generate_calls, 3)

    async def test_embed_text_and_answer_question(self) -> None:
        fake_client = _FakeClient(
            generate_outcomes=[SimpleNamespace(text="<b>🔎 Відповідь з бази знань</b>")],
            embed_outcomes=[SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])])],
        )
        summarizer = GeminiSummarizer(api_key="test-key", client=fake_client)

        vec = await summarizer.embed_text("B2B SaaS idea")
        self.assertEqual(vec, [0.1, 0.2, 0.3])
        self.assertEqual(fake_client.models.embed_calls, 1)

        answer = await summarizer.answer_question("З чого почати?", _make_posts(2))
        self.assertEqual(answer, "<b>🔎 Відповідь з бази знань</b>")
        self.assertEqual(fake_client.models.generate_calls, 1)


if __name__ == "__main__":
    unittest.main()
