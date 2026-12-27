import csv
import io
import json
import math
import re
from decimal import Decimal, InvalidOperation


MAX_DATA_BYTES = 2 * 1024 * 1024
MAX_DATA_ROWS = 2000
MAX_DATA_COLUMNS = 30
CHART_TYPES = {"bar", "line", "pie", "doughnut", "scatter", "area"}


class DatasetError(ValueError):
    pass


def _parse_rows(text, source):
    text = text.lstrip("\ufeff")
    try:
        rows = [row for row in csv.reader(io.StringIO(text), strict=True) if any(cell.strip() for cell in row)]
    except csv.Error as error:
        raise DatasetError("The dataset is not valid CSV.") from error

    if len(rows) < 3:
        raise DatasetError("Provide a CSV header and at least two rows of data.")
    if len(rows) - 1 > MAX_DATA_ROWS:
        raise DatasetError(f"CSV files are limited to {MAX_DATA_ROWS} data rows.")

    columns = [cell.strip() for cell in rows[0]]
    if not 2 <= len(columns) <= MAX_DATA_COLUMNS:
        raise DatasetError(f"CSV files must contain between 2 and {MAX_DATA_COLUMNS} columns.")
    if any(not column for column in columns):
        raise DatasetError("Every CSV column needs a header.")
    if len({column.casefold() for column in columns}) != len(columns):
        raise DatasetError("CSV column headers must be unique.")

    records = []
    for row_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(columns):
            raise DatasetError(f"CSV row {row_number} has a different number of values than the header.")
        records.append({column: value.strip() for column, value in zip(columns, row)})
    return {"columns": columns, "rows": records, "source": source}


def _markdown_table_from_query(query):
    lines = str(query or "").splitlines()
    tables = []
    index = 0
    while index + 1 < len(lines):
        if "|" not in lines[index] or "|" not in lines[index + 1]:
            index += 1
            continue
        separator = [cell.strip() for cell in lines[index + 1].strip().strip("|").split("|")]
        if not separator or not all(re.fullmatch(r":?-{3,}:?", cell) for cell in separator):
            index += 1
            continue

        table_lines = [lines[index]]
        cursor = index + 2
        while cursor < len(lines) and "|" in lines[cursor]:
            table_lines.append(lines[cursor])
            cursor += 1

        def split_row(line):
            return [cell.strip() for cell in line.strip().strip("|").split("|")]

        rows = [split_row(line) for line in table_lines]
        if len(rows) >= 3 and all(len(row) == len(rows[0]) for row in rows):
            csv_buffer = io.StringIO()
            csv.writer(csv_buffer, lineterminator="\n").writerows(rows)
            tables.append(csv_buffer.getvalue())
        index = cursor
    if len(tables) > 1:
        raise DatasetError("Include one dataset at a time so ThinkTank can identify the intended chart data.")
    return tables[0] if tables else None


def extract_dataset(query, csv_upload=None):
    if csv_upload is not None:
        if not isinstance(csv_upload, str):
            raise DatasetError("The uploaded CSV could not be read as text.")
        if len(csv_upload.encode("utf-8")) > MAX_DATA_BYTES:
            raise DatasetError("CSV uploads must be 2 MB or smaller.")
        if _markdown_table_from_query(query) or re.search(
            r"```csv\s*\n.*?```",
            str(query or ""),
            flags=re.IGNORECASE | re.DOTALL,
        ):
            raise DatasetError("Provide either an uploaded CSV or data in the question, not both.")
        return _parse_rows(csv_upload, "CSV upload")

    csv_blocks = re.findall(r"```csv\s*\n(.*?)```", str(query or ""), flags=re.IGNORECASE | re.DOTALL)
    if len(csv_blocks) > 1:
        raise DatasetError("Include one CSV dataset at a time.")
    if csv_blocks:
        if _markdown_table_from_query(query):
            raise DatasetError("Provide either a CSV block or a table in the question, not both.")
        if len(csv_blocks[0].encode("utf-8")) > MAX_DATA_BYTES:
            raise DatasetError("CSV data in the question must be 2 MB or smaller.")
        return _parse_rows(csv_blocks[0], "CSV in question")

    markdown_table = _markdown_table_from_query(query)
    return _parse_rows(markdown_table, "table in question") if markdown_table else None


def _numeric_cell(value):
    text = str(value).strip()
    if not text:
        raise DatasetError("Selected chart data contains missing values.")
    match = re.fullmatch(
        r"([$€£¥])?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(%)?",
        text,
    )
    if not match:
        raise DatasetError(f"Selected chart value {text!r} is not a supported number.")
    try:
        number = Decimal(match.group(2).replace(",", ""))
    except InvalidOperation as error:
        raise DatasetError(f"Selected chart value {text!r} is not a valid number.") from error
    if not number.is_finite() or not math.isfinite(float(number)):
        raise DatasetError("Chart data must contain finite numeric values.")
    unit = match.group(1) or match.group(3) or None
    return float(number), unit


def _header_unit(header):
    match = re.search(r"(?:\(([^()]*)\)|\[([^\[\]]*)\])\s*$", header)
    return (match.group(1) or match.group(2)).strip() if match else None


def _unit_for_column(header, parsed_values):
    header_unit = _header_unit(header)
    cell_units = {unit for _, unit in parsed_values if unit}
    if len(cell_units) > 1:
        raise DatasetError(f"Column {header!r} mixes incompatible units.")
    cell_unit = next(iter(cell_units), None)
    if header_unit and cell_unit and header_unit.casefold() not in {
        cell_unit.casefold(),
        {"$": "usd", "€": "eur", "£": "gbp", "¥": "jpy"}.get(cell_unit, cell_unit).casefold(),
    }:
        raise DatasetError(f"Column {header!r} has values that conflict with its declared unit.")
    if header_unit:
        return header_unit
    currency_unit = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
    return currency_unit.get(cell_unit, cell_unit)


def build_chart_spec(dataset, plan):
    if not isinstance(dataset, dict) or not isinstance(plan, dict):
        raise DatasetError("A chart requires a dataset and a valid analyst specification.")

    chart_type = plan.get("type")
    title = plan.get("title")
    x_key = plan.get("x_key")
    y_keys = plan.get("y_keys")
    columns = dataset.get("columns", [])
    rows = dataset.get("rows", [])
    if not columns or len(rows) < 2:
        raise DatasetError("A chart requires at least two rows of data.")
    if not isinstance(chart_type, str) or chart_type not in CHART_TYPES:
        raise DatasetError("The requested chart type is not supported.")
    if not isinstance(title, str) or not title.strip() or len(title) > 160:
        raise DatasetError("The chart needs a short, meaningful title.")
    if not isinstance(x_key, str) or x_key not in columns:
        raise DatasetError("The chart's X-axis field does not exist in the supplied dataset.")
    if (
        not isinstance(y_keys, list)
        or not y_keys
        or not all(isinstance(key, str) and key in columns for key in y_keys)
    ):
        raise DatasetError("The chart's Y-axis fields must match columns in the supplied dataset.")
    if len(set(y_keys)) != len(y_keys) or x_key in y_keys:
        raise DatasetError("Chart fields must be distinct.")
    if chart_type in {"pie", "doughnut"} and len(y_keys) != 1:
        raise DatasetError("Pie and doughnut charts require exactly one numeric series.")
    if chart_type == "scatter" and len(y_keys) != 1:
        raise DatasetError("Scatter charts require one Y-axis field.")

    x_values = [row.get(x_key, "") for row in rows]
    if any(not value for value in x_values):
        raise DatasetError("The selected X-axis field contains missing values.")

    x_numbers = None
    x_unit = _header_unit(x_key)
    if chart_type == "scatter":
        parsed_x = [_numeric_cell(value) for value in x_values]
        x_numbers = [number for number, _ in parsed_x]
        x_unit = _unit_for_column(x_key, parsed_x)

    labels = [str(value) for value in x_values]
    datasets = []
    y_units = []
    for y_key in y_keys:
        raw_values = [row.get(y_key, "") for row in rows]
        parsed = [_numeric_cell(value) for value in raw_values]
        values = [number for number, _ in parsed]
        unit = _unit_for_column(y_key, parsed)
        y_units.append(unit)

        if chart_type in {"pie", "doughnut"} and any(value < 0 for value in values):
            raise DatasetError("Pie and doughnut charts cannot represent negative values.")
        if chart_type in {"pie", "doughnut"} and sum(values) <= 0:
            raise DatasetError("Pie and doughnut charts need a positive total.")

        data = (
            [{"x": x_value, "y": y_value} for x_value, y_value in zip(x_numbers, values)]
            if chart_type == "scatter"
            else values
        )
        datasets.append({"label": y_key, "unit": unit, "data": data})

    if len(set(y_units)) > 1:
        raise DatasetError("All chart series must use the same unit to share one Y-axis.")

    if chart_type == "scatter":
        labels = []

    y_unit = y_units[0] if len(set(y_units)) == 1 else None
    explanation = plan.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        explanation = "This chart visualizes only the values in the supplied dataset."

    return {
        "version": 1,
        "type": chart_type,
        "title": title.strip(),
        "x_axis": {"label": x_key, "unit": x_unit},
        "y_axis": {
            "label": ", ".join(y_keys) if len(y_keys) > 1 else y_keys[0],
            "unit": y_unit,
        },
        "labels": labels,
        "datasets": datasets,
        "source": dataset.get("source", "provided dataset"),
        "explanation": explanation.strip(),
    }


def parse_visual_analysis(text):
    content = str(text or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        content = fenced.group(1)
    try:
        result = json.loads(content)
    except (TypeError, ValueError) as error:
        raise DatasetError("The analyst did not return valid structured visual data.") from error
    if not isinstance(result, dict):
        raise DatasetError("The analyst visual response must be a JSON object.")
    return result
