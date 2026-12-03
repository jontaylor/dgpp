"""Allow a training process to consume frozen-prefix chunks as their transfer completes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

def install(rows_path, root, *, prefetch=False):
    from exl3_mlx import stqtrain
    from exl3_mlx.prefix.writer import canonical, entry_name
    entries = {}
    keys = {}
    checked = set()
    for line in rows_path.read_text().splitlines():
        tokens = json.loads(line)["input_ids"][:-1]
        key = stqtrain.tokens_hex(tokens)
        directory = root / entry_name(tokens)
        if key in entries:
            raise ValueError(f"Duplicate prefix in {rows_path}")
        entries[key] = directory
        keys[directory] = key

    def index_entries(directory):
        if Path(directory) != root:
            raise ValueError(f"Unexpected prefix root {directory}")
        return entries

    original = stqtrain.load_entry
    pending = {}
    pool = ThreadPoolExecutor(2) if prefetch else None

    def verify(path):
        deadline = time.monotonic() + 3600
        while not (path / ".ready").is_file():
            if time.monotonic() > deadline:
                raise RuntimeError(f"Timed out waiting for prefix transfer {path.name}")
            time.sleep(5)
        record = json.loads((path / "entry.json").read_text())
        binding = json.loads((root / "binding.json").read_text())["binding"]
        if (record["key"]["tokens_hex"] != keys[path] or
                record["binding_sha256"] != hashlib.sha256(canonical(binding)).hexdigest() or
                binding["boundary"] != 20):
            raise ValueError(f"Prefix does not match this training row or checkpoint binding at {path}")
        stqtrain.entry_receipt(path, boundary=20, check_sha=True)

    def load_entry(directory, *args, **kwargs):
        path = Path(directory)
        if path not in checked:
            future = pending.pop(path, None)
            if future is None:
                verify(path)
            else:
                future.result()
            checked.add(path)
        return original(path, *args, **kwargs)

    def prefetch_rows(rows):
        if pool is None:
            return
        for row in rows:
            path = Path(row["entry"])
            if path not in checked and path not in pending and (path / ".ready").is_file():
                pending[path] = pool.submit(verify, path)

    if pool is not None:
        from exl3_mlx import loop_sft
        previous = loop_sft.LoopSFT.train_step
        def train_step(self):
            # Reading the immutable payload for its receipt warms the file cache for mx.load.
            for step in range(self.step, min(self.step + 2, self.cfg.steps)):
                for rows, _ in self.plan(step):
                    prefetch_rows(rows)
            return previous(self)
        loop_sft.LoopSFT.train_step = train_step

    stqtrain.index_entries = index_entries
    stqtrain.load_entry = load_entry
    return prefetch_rows
