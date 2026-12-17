"""The extractor of python code blocks in Markdown pages."""

from pathlib import Path

from tests.utils.markdown import python_blocks


def test_block_extractor_finds_indented_fences(tmp_path: Path) -> None:
    """A fence inside a list item or card is a block too, not skipped text."""
    sample = "- item\n\n    ```python\n    x = 1\n    ```\n\n```python\ny = x + 1\n```\n"
    page = tmp_path / "page.md"
    page.write_text(sample, encoding="utf-8")

    assert python_blocks(page) == ["x = 1\n", "y = x + 1\n"]
