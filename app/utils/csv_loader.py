"""Pack adjacent CSV records without dropping cells or repeating column names per cell."""

import csv
import io
from pathlib import Path
from typing import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


def csv_line(values: list[str]) -> str:
    output = io.StringIO()
    csv.writer(output, lineterminator="\n").writerow(values)
    return output.getvalue()


class PackedCSVLoader(BaseLoader):
    def __init__(self, filepath: str, chunk_size: int = 1500):
        self.filepath = filepath
        self.chunk_size = max(1, chunk_size)

    def lazy_load(self) -> Iterator[Document]:
        with Path(self.filepath).open(encoding="utf-8-sig", newline="") as stream:
            records = csv.reader(stream)
            columns = next(records, None)
            if columns is None:
                return
            header = csv_line(columns)
            lines: list[str] = []
            start = 0
            end = 0
            length = len(header)

            def document() -> Document:
                return Document(
                    page_content=header + "".join(lines),
                    metadata={
                        "source": self.filepath,
                        "row": start,
                        "row_start": start,
                        "row_end": end,
                        "csv_rows": len(lines),
                    },
                )

            for index, values in enumerate(records):
                if not values:
                    continue
                if len(values) != len(columns):
                    raise ValueError(
                        f"CSV record {index + 1} has {len(values)} cells; expected {len(columns)}"
                    )
                line = csv_line(values)
                if lines and length + len(line) > self.chunk_size:
                    yield document()
                    lines = []
                    length = len(header)
                if not lines:
                    start = index
                end = index
                lines.append(line)
                length += len(line)
            if lines:
                yield document()
