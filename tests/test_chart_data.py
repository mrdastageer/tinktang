import unittest

from utils.chart_data import DatasetError, build_chart_spec, extract_dataset


class TestDatasetExtraction(unittest.TestCase):
    def test_extracts_uploaded_csv_and_preserves_values_with_commas(self):
        dataset = extract_dataset(
            "Compare revenue by region",
            "Region,Revenue (USD)\nNorth,\"1,200\"\nSouth,\"1,450\"\n",
        )

        self.assertEqual(dataset["source"], "CSV upload")
        self.assertEqual(dataset["rows"][0]["Revenue (USD)"], "1,200")

    def test_extracts_markdown_table_with_quoted_commas(self):
        dataset = extract_dataset(
            "Compare these figures:\n\n"
            "| Region | Revenue (USD) |\n"
            "| --- | ---: |\n"
            "| North | 1,200 |\n"
            "| South | 1,450 |"
        )

        self.assertEqual(dataset["columns"], ["Region", "Revenue (USD)"])
        self.assertEqual(dataset["rows"][0]["Revenue (USD)"], "1,200")

    def test_rejects_malformed_rows_and_missing_data(self):
        with self.assertRaisesRegex(DatasetError, "different number of values"):
            extract_dataset("data", "Name,Value\nA,1\nB,2,3")

        dataset = extract_dataset("data", "Name,Value\nA,1\nB,")
        with self.assertRaisesRegex(DatasetError, "missing values"):
            build_chart_spec(
                dataset,
                {
                    "type": "bar",
                    "title": "Values",
                    "x_key": "Name",
                    "y_keys": ["Value"],
                },
            )

    def test_requires_a_single_dataset_source(self):
        with self.assertRaisesRegex(DatasetError, "either an uploaded CSV or data"):
            extract_dataset(
                "| Name | Value |\n| --- | ---: |\n| A | 1 |\n| B | 2 |",
                "Name,Value\nA,1\nB,2",
            )

    def test_rejects_duplicate_headers_and_oversized_csv(self):
        with self.assertRaisesRegex(DatasetError, "headers must be unique"):
            extract_dataset("data", "Value,value\nA,1\nB,2")

        with self.assertRaisesRegex(DatasetError, "2 MB or smaller"):
            extract_dataset("data", "Name,Value\nA," + ("1" * (2 * 1024 * 1024)))


class TestChartSpecification(unittest.TestCase):
    def setUp(self):
        self.dataset = extract_dataset(
            "Monthly figures",
            'Month,Sales (USD),Visitors\nJan,"$1,000",100\nFeb,"$1,200",125\n',
        )

    def test_builds_category_chart_with_units_and_source(self):
        chart = build_chart_spec(
            self.dataset,
            {
                "type": "bar",
                "title": "Monthly sales",
                "x_key": "Month",
                "y_keys": ["Sales (USD)"],
                "explanation": "Sales increased from January to February.",
            },
        )

        self.assertEqual(chart["type"], "bar")
        self.assertEqual(chart["x_axis"], {"label": "Month", "unit": None})
        self.assertEqual(chart["y_axis"], {"label": "Sales (USD)", "unit": "USD"})
        self.assertEqual(chart["datasets"][0]["data"], [1000.0, 1200.0])
        self.assertEqual(chart["source"], "CSV upload")

    def test_supports_each_valid_chart_type(self):
        for chart_type in ("bar", "line", "area", "pie", "doughnut"):
            with self.subTest(chart_type=chart_type):
                chart = build_chart_spec(
                    self.dataset,
                    {
                        "type": chart_type,
                        "title": "Monthly data",
                        "x_key": "Month",
                        "y_keys": ["Visitors"],
                    },
                )
                self.assertEqual(chart["type"], chart_type)

    def test_scatter_requires_and_uses_two_numeric_fields(self):
        chart = build_chart_spec(
            self.dataset,
            {
                "type": "scatter",
                "title": "Sales and visitors",
                "x_key": "Visitors",
                "y_keys": ["Sales (USD)"],
            },
        )

        self.assertEqual(chart["x_axis"], {"label": "Visitors", "unit": None})
        self.assertEqual(
            chart["datasets"][0]["data"],
            [{"x": 100.0, "y": 1000.0}, {"x": 125.0, "y": 1200.0}],
        )

    def test_rejects_invalid_fields_types_and_pie_values(self):
        base = {
            "type": "bar",
            "title": "Monthly data",
            "x_key": "Month",
            "y_keys": ["Visitors"],
        }
        with self.assertRaisesRegex(DatasetError, "not supported"):
            build_chart_spec(self.dataset, {**base, "type": []})
        with self.assertRaisesRegex(DatasetError, "Y-axis fields"):
            build_chart_spec(self.dataset, {**base, "y_keys": [{}]})
        with self.assertRaisesRegex(DatasetError, "exactly one"):
            build_chart_spec(
                self.dataset,
                {**base, "type": "pie", "y_keys": ["Visitors", "Sales (USD)"]},
            )

        negative = extract_dataset("parts", "Part,Share\nA,-1\nB,2\n")
        with self.assertRaisesRegex(DatasetError, "negative values"):
            build_chart_spec(
                negative,
                {
                    "type": "pie",
                    "title": "Shares",
                    "x_key": "Part",
                    "y_keys": ["Share"],
                },
            )

    def test_rejects_conflicting_units_and_non_finite_numbers(self):
        mixed = extract_dataset("data", "Item,Value\nA,$1\nB,2%\n")
        with self.assertRaisesRegex(DatasetError, "mixes incompatible units"):
            build_chart_spec(
                mixed,
                {
                    "type": "bar",
                    "title": "Values",
                    "x_key": "Item",
                    "y_keys": ["Value"],
                },
            )

        non_finite = extract_dataset("data", "Item,Value\nA,1e999\nB,2\n")
        with self.assertRaisesRegex(DatasetError, "not a supported number"):
            build_chart_spec(
                non_finite,
                {
                    "type": "bar",
                    "title": "Values",
                    "x_key": "Item",
                    "y_keys": ["Value"],
                },
            )

    def test_rejects_mixed_units_on_a_shared_axis(self):
        dataset = extract_dataset(
            "Compare unrelated units",
            'Month,Revenue (USD),Conversion (%)\nJan,"100",2\nFeb,"120",3\n',
        )
        with self.assertRaisesRegex(DatasetError, "same unit"):
            build_chart_spec(
                dataset,
                {
                    "type": "line",
                    "title": "Mixed units",
                    "x_key": "Month",
                    "y_keys": ["Revenue (USD)", "Conversion (%)"],
                },
            )


if __name__ == "__main__":
    unittest.main()
