from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


class CsvCheckpointStore:
    """
    CSV-backed checkpoint store that can resume interrupted experiments,
    skip completed runs, and prevent duplicate result rows.
    """

    def __init__(self, path: Path, key_columns: Iterable[str]):
        self.path = Path(path)
        self.key_columns = list(key_columns)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._df = self._load()
        self._dedupe_and_persist()

    def _load(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(self.path)
        except Exception:
            return pd.DataFrame()

    def _dedupe_and_persist(self) -> None:
        if self._df.empty:
            return

        present_keys = [col for col in self.key_columns if col in self._df.columns]
        if present_keys:
            self._df = self._df.drop_duplicates(subset=present_keys, keep="last").reset_index(drop=True)
            self._write(self._df)

    def _write(self, df: pd.DataFrame) -> None:
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        df.to_csv(tmp_path, index=False)
        tmp_path.replace(self.path)

    def rows(self) -> pd.DataFrame:
        return self._df.copy()

    def has(self, row: dict[str, object]) -> bool:
        if self._df.empty:
            return False
        mask = pd.Series(True, index=self._df.index)
        for key in self.key_columns:
            if key not in row or key not in self._df.columns:
                return False
            mask &= self._df[key].astype(str) == str(row[key])
        return bool(mask.any())

    def append(self, row: dict[str, object]) -> bool:
        if self.has(row):
            return False

        new_row = pd.DataFrame([row])
        if self._df.empty:
            self._df = new_row
        else:
            self._df = pd.concat([self._df, new_row], ignore_index=True, sort=False)

        self._dedupe_and_persist()
        return True
