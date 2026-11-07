import csv
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path


source = Path(__file__).resolve().parents[2] / "app/utils/csv_loader.py"
spec = importlib.util.spec_from_file_location("csv_loader", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
PackedCSVLoader = module.PackedCSVLoader


class CSVPackingTests(unittest.TestCase):
    def load(self, rows, limit=1500):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.csv"
            with path.open("w", newline="", encoding="utf-8-sig") as stream:
                csv.writer(stream).writerows(rows)
            return list(PackedCSVLoader(str(path), chunk_size=limit).lazy_load())

    def test_all_records_are_preserved_once_with_header_in_each_chunk(self):
        rows = [["store", "sales"], *[[str(i), str(i * 2)] for i in range(100)]]
        documents = self.load(rows, limit=100)
        self.assertLess(len(documents), 100)
        restored = []
        for document in documents:
            parsed = list(csv.reader(io.StringIO(document.page_content)))
            self.assertEqual(parsed[0], rows[0])
            restored.extend(parsed[1:])
            self.assertLessEqual(len(document.page_content), 100)
        self.assertEqual(restored, rows[1:])
        self.assertEqual(sum(d.metadata["csv_rows"] for d in documents), 100)

    def test_quoted_newlines_commas_unicode_and_duplicate_headers_are_preserved(self):
        rows = [["label", "label"], ["Batam, Indonesia", 'baris 1\nbaris 2 "uji"'], ["日本", ""]]
        documents = self.load(rows, limit=45)
        restored = [
            row for d in documents
            for row in list(csv.reader(io.StringIO(d.page_content)))[1:]
        ]
        self.assertEqual(restored, rows[1:])
        self.assertEqual(documents[0].metadata["row_start"], 0)
        self.assertEqual(documents[-1].metadata["row_end"], 1)

    def test_oversized_record_is_not_truncated(self):
        rows = [["text"], ["x" * 2000]]
        documents = self.load(rows, limit=100)
        self.assertEqual(list(csv.reader(io.StringIO(documents[0].page_content))), rows)

    def test_multisection_report_preserves_rows_with_different_widths(self):
        rows = [["Report"], ["Period", "2026-11"], ["Section"], ["Metric", "Value", "Note"], ["Requests", "42", "ok"]]
        documents = self.load(rows, limit=35)
        restored = [row for document in documents for row in list(csv.reader(io.StringIO(document.page_content)))[1:]]
        self.assertEqual(restored, rows[1:])

    def test_empty_file_has_no_documents(self):
        self.assertEqual(self.load([]), [])


if __name__ == "__main__":
    unittest.main()
