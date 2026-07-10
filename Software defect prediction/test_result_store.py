from pathlib import Path
import shutil

from utils.result_store import CsvCheckpointStore


tmp_dir = Path(__file__).resolve().parent / "_tmp_result_store"
if tmp_dir.exists():
    shutil.rmtree(tmp_dir)
tmp_dir.mkdir(parents=True, exist_ok=True)

path = tmp_dir / "checkpoint.csv"
store = CsvCheckpointStore(path, key_columns=["Dataset", "Model"])

assert store.append({"Dataset": "ant-1.7", "Model": "RF", "AUC": 0.81}) is True
assert store.append({"Dataset": "ant-1.7", "Model": "RF", "AUC": 0.99}) is False
assert store.append({"Dataset": "ant-1.7", "Model": "LR", "AUC": 0.78}) is True
assert store.has({"Dataset": "ant-1.7", "Model": "RF"}) is True
assert len(store.rows()) == 2

reloaded = CsvCheckpointStore(path, key_columns=["Dataset", "Model"])
assert len(reloaded.rows()) == 2
assert reloaded.has({"Dataset": "ant-1.7", "Model": "LR"}) is True

shutil.rmtree(tmp_dir)

print("CsvCheckpointStore tests passed.")
