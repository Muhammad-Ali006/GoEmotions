from __future__ import annotations

import unittest

from src.preprocess import (
    bert_text,
    clean_reddit,
    clean_text,
    ensure_nltk_data,
    missing_nltk_resources,
    preprocess,
)


class PreprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_nltk_data()

    def test_nltk_resources_are_available(self) -> None:
        self.assertEqual(missing_nltk_resources(), [])

    def test_clean_reddit_removes_urls_and_subreddits(self) -> None:
        result = clean_reddit(
            "lol check /r/funny &amp; https://reddit.com/xyz"
        )
        self.assertEqual(result, "lol check  & ")

    def test_golden_clean_and_bert_text(self) -> None:
        example = "OMG I didn't expect that 😂😂 [NAME] is sooooo funny!!! /r/funny"
        self.assertEqual(
            clean_text(example),
            "oh god not expect face tear joy face tear joy name soo funny",
        )
        self.assertEqual(
            bert_text(example),
            "OMG I didn't expect that face with tears of joy face with tears of joy name is sooooo funny!!!",
        )

    def test_preprocess_keeps_negation_words(self) -> None:
        cleaned = preprocess("I am not happy")
        self.assertIn("not", cleaned.split())
        self.assertNotIn("i", cleaned.split())
        self.assertNotIn("am", cleaned.split())

    def test_empty_text_returns_empty_string(self) -> None:
        self.assertEqual(clean_text(""), "")
        self.assertEqual(bert_text(""), "")


if __name__ == "__main__":
    unittest.main()
