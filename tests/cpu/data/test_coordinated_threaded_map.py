"""The threaded coordinated map hands each table of the input columns to its function once, with the thread count and
block size, and keeps row order; a table holds a bounded amount of text."""

import time

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import coordinated_threaded_map


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("rows", [1, 7, 100, 1000])
def test_each_table_runs_once_and_rows_keep_their_order(tmp_path, monkeypatch, threads, rows):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(coordinated_map, "_BLOCKS_PER_THREAD", 2)
    source = Dataset.from_dict({"text": [f"t{index}" for index in range(rows)], "other": list(range(rows))})
    firsts = []

    def double(table: pa.Table, table_threads: int, block_rows: int) -> pa.Table:
        assert (table.column_names, table_threads, block_rows) == (["text"], threads, 7)
        texts = table.column("text").to_pylist()
        firsts.append(texts[0])
        if texts[0] == "t0":  # the first table finishes after the ones running beside it
            time.sleep(0.2)
        return pa.table({"doubled": [2 * int(text[1:]) for text in texts]})

    result = coordinated_threaded_map(source, double, "doubling", threads, 7, ["text", "absent"])
    assert result.column_names == ["doubled"]
    assert result["doubled"] == [2 * index for index in range(rows)]
    assert sorted(firsts, key=lambda text: int(text[1:])) == [f"t{index}" for index in range(0, rows, threads * 2 * 7)]


def test_a_table_holds_at_most_its_text_budget_unless_one_row_alone_exceeds_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(coordinated_map, "_TABLE_TEXT_BYTES", 100)
    sizes = [30, 30, 30, 30, 250, 10, None, 60, 60, 1, 1, 1, 1, 1, 1, 1, 1]
    source = Dataset.from_dict({"text": [None if size is None else "x" * size for size in sizes], "row": range(17)})
    tables = []

    def lengths(table: pa.Table, threads: int, block_rows: int) -> pa.Table:
        tables.append(table.column("row").to_pylist())
        return pa.table({"length": [len(text or "") for text in table.column("text").to_pylist()]})

    # Tables of at most 4 blocks of 2 rows, on one thread.
    result = coordinated_threaded_map(source, lengths, "measuring", 1, 2, ["text", "row"])
    assert result["length"] == [size or 0 for size in sizes]
    groups = [[sizes[row] or 0 for row in table] for table in sorted(tables)]
    assert groups == [[30, 30, 30], [30], [250], [10, 0, 60], [60, 1, 1, 1, 1, 1, 1, 1], [1]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
