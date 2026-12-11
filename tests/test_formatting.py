"""Tests for Telegram HTML sanitization and message splitting."""

from __future__ import annotations

import unittest

from src.formatting import sanitize_telegram_html, split_telegram_message, strip_html_tags


class FormattingTests(unittest.TestCase):
    def test_sanitize_telegram_html_strips_unsupported_and_preserves_valid(self) -> None:
        raw = (
            "```html\n"
            "<p><b>#1. AI Tool</b></p>"
            "<ul><li>First point<br/>Second line</li></ul>"
            '<a href="https://example.com">Source</a>'
            "\n```"
        )
        cleaned = sanitize_telegram_html(raw)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("<ul>", cleaned)
        self.assertNotIn("<br", cleaned)
        self.assertIn("<b>#1. AI Tool</b>", cleaned)
        self.assertIn("• First point\nSecond line", cleaned)
        self.assertIn('<a href="https://example.com">Source</a>', cleaned)

    def test_strip_html_tags(self) -> None:
        html = '<b>Title</b> and <a href="https://a.b">link</a>'
        self.assertEqual(strip_html_tags(html), "Title and link")

    def test_split_telegram_message_respects_max_len(self) -> None:
        paragraphs = [f"Paragraph {i}: " + ("word " * 20).strip() for i in range(10)]
        full_text = "\n\n".join(paragraphs)
        chunks = split_telegram_message(full_text, max_len=250)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk)
            self.assertLessEqual(len(chunk), 250)
        self.assertEqual("\n\n".join(chunks), full_text)

    def test_split_telegram_message_hard_slice_without_spaces(self) -> None:
        long_token = "x" * 95
        chunks = split_telegram_message(long_token, max_len=40)
        self.assertEqual([len(c) for c in chunks], [40, 40, 15])


if __name__ == "__main__":
    unittest.main()
