import json
import html
import math
import re

from markdown_it import MarkdownIt


_CHART_BLOCK = re.compile(r"```thinktank-chart\s*\n(.*?)\n```", re.DOTALL)
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?!\d)")
_CHART_OMITTED = (
    "Chart omitted because its numeric values were not explicitly provided "
    "in the question."
)
_MARKDOWN = MarkdownIt("default", {"html": False})
_MARKDOWN.renderer.rules["image"] = (
    lambda tokens, index, options, env: html.escape(tokens[index].content)
)


def _number_values(text):
    values = set()
    for token in _NUMBER.findall(text or ""):
        normalized = token.replace(",", "").rstrip("%")
        try:
            values.add(float(normalized))
        except ValueError:
            continue
    return values


def _is_supported_chart(payload, source_numbers, source_query):
    if not isinstance(payload, dict) or payload.get("type") not in {"bar", "line", "pie"}:
        return False
    if not isinstance(payload.get("title"), str) or not payload["title"].strip():
        return False

    labels = payload.get("labels")
    datasets = payload.get("datasets")
    if not isinstance(labels, list) or not labels or not all(
        isinstance(label, str) and label.strip() for label in labels
    ):
        return False
    if not all(_text_is_in_query(label, source_query) for label in labels):
        return False
    if not isinstance(datasets, list) or not datasets:
        return False
    if payload["type"] == "pie" and len(datasets) != 1:
        return False

    for dataset in datasets:
        if not isinstance(dataset, dict) or not isinstance(dataset.get("label"), str):
            return False
        if not _text_is_in_query(dataset["label"], source_query):
            return False
        values = dataset.get("values")
        if not isinstance(values, list) or len(values) != len(labels):
            return False
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            if not math.isfinite(value) or float(value) not in source_numbers:
                return False
            if payload["type"] == "pie" and value < 0:
                return False
    return True


def _text_is_in_query(value, source_query):
    return bool(
        re.search(
            rf"(?<!\w){re.escape(value.strip())}(?!\w)",
            source_query,
            flags=re.IGNORECASE,
        )
    )


def _keep_only_question_grounded_charts(markdown, source_query):
    source_numbers = _number_values(source_query)

    def replace_chart(match):
        try:
            chart = json.loads(match.group(1))
        except json.JSONDecodeError:
            return _CHART_OMITTED
        if not _is_supported_chart(chart, source_numbers, source_query):
            return _CHART_OMITTED
        return match.group(0)

    return _CHART_BLOCK.sub(replace_chart, markdown)


def render_answer_markdown(markdown, source_query=""):
    """Render safe Markdown and omit charts with values absent from the query."""
    content = str(markdown or "")
    content = _keep_only_question_grounded_charts(content, str(source_query or ""))
    return _MARKDOWN.render(content)
