"""Tests for resolve_reasoning_content - Bedrock Converse format support."""
import unittest
from unittest.mock import MagicMock

from ag_ui_langgraph.utils import resolve_reasoning_content


class TestResolveReasoningContentBedrockConverse(unittest.TestCase):
    """Tests for Bedrock Converse reasoning_content format in resolve_reasoning_content."""

    def _make_chunk(self, content, additional_kwargs=None):
        chunk = MagicMock()
        chunk.content = content
        chunk.additional_kwargs = additional_kwargs or {}
        return chunk

    def test_bedrock_converse_text_only(self):
        """Bedrock Converse block with text but no signature."""
        chunk = self._make_chunk([
            {
                "type": "reasoning_content",
                "reasoning_content": {"text": "Let me think about this..."},
            }
        ])
        result = resolve_reasoning_content(chunk)
        self.assertIsNotNone(result)
        self.assertEqual(result["text"], "Let me think about this...")
        self.assertEqual(result["type"], "text")
        self.assertEqual(result["index"], 0)
        self.assertNotIn("signature", result)

    def test_bedrock_converse_with_signature(self):
        """Bedrock Converse block with both text and signature."""
        chunk = self._make_chunk([
            {
                "type": "reasoning_content",
                "reasoning_content": {
                    "text": "Step by step reasoning...",
                    "signature": "abc123sig",
                },
            }
        ])
        result = resolve_reasoning_content(chunk)
        self.assertIsNotNone(result)
        self.assertEqual(result["text"], "Step by step reasoning...")
        self.assertEqual(result["signature"], "abc123sig")

    def test_bedrock_converse_with_custom_index(self):
        """Bedrock Converse block with explicit index."""
        chunk = self._make_chunk([
            {
                "type": "reasoning_content",
                "reasoning_content": {"text": "thinking..."},
                "index": 3,
            }
        ])
        result = resolve_reasoning_content(chunk)
        self.assertIsNotNone(result)
        self.assertEqual(result["index"], 3)

    def test_bedrock_converse_empty_text(self):
        """Bedrock Converse block with empty text returns None."""
        chunk = self._make_chunk([
            {
                "type": "reasoning_content",
                "reasoning_content": {"text": ""},
            }
        ])
        result = resolve_reasoning_content(chunk)
        self.assertIsNone(result)

    def test_bedrock_converse_missing_reasoning_content(self):
        """Block type is reasoning_content but inner dict is missing."""
        chunk = self._make_chunk([
            {"type": "reasoning_content"}
        ])
        result = resolve_reasoning_content(chunk)
        self.assertIsNone(result)

    def test_bedrock_converse_empty_reasoning_content(self):
        """Block type is reasoning_content but inner dict is empty."""
        chunk = self._make_chunk([
            {"type": "reasoning_content", "reasoning_content": {}}
        ])
        result = resolve_reasoning_content(chunk)
        self.assertIsNone(result)


class TestResolveReasoningContentExistingFormats(unittest.TestCase):
    """Regression tests ensuring existing formats still work alongside Bedrock."""

    def _make_chunk(self, content, additional_kwargs=None):
        chunk = MagicMock()
        chunk.content = content
        chunk.additional_kwargs = additional_kwargs or {}
        return chunk

    def test_anthropic_thinking_format(self):
        """Old langchain-anthropic thinking format still works."""
        chunk = self._make_chunk([
            {"type": "thinking", "thinking": "deep thought"}
        ])
        result = resolve_reasoning_content(chunk)
        self.assertIsNotNone(result)
        self.assertEqual(result["text"], "deep thought")

    def test_langchain_reasoning_format(self):
        """New LangChain standardized reasoning format still works."""
        chunk = self._make_chunk([
            {"type": "reasoning", "reasoning": "step by step"}
        ])
        result = resolve_reasoning_content(chunk)
        self.assertIsNotNone(result)
        self.assertEqual(result["text"], "step by step")

    def test_empty_content_returns_none(self):
        """Empty content falls through to additional_kwargs check."""
        chunk = self._make_chunk([], additional_kwargs={})
        result = resolve_reasoning_content(chunk)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
