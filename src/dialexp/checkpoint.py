import fcntl
import hashlib
import json
import os
from pathlib import Path


def signature(settings, inputs):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in inputs:
        digest.update(str(path).encode())
        with open(path, "rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


class Checkpoint:
    def __init__(self, output, fingerprint):
        self.output = Path(output)
        self.partial = self.output.with_name(self.output.name + ".partial")
        self.lock_path = self.output.with_name(self.output.name + ".lock")
        self.fingerprint = fingerprint
        self.rows = {}
        self.skipped = set()

    def __enter__(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.lock_path.open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.file = self.partial.open("a+b")
            self.file.seek(0)
            lines = self.file.readlines()
            if lines and not lines[-1].endswith(b"\n"):
                self.file.truncate(sum(map(len, lines[:-1])))
                lines.pop()
            if not lines:
                self._write({"checkpoint_signature": self.fingerprint})
            else:
                if json.loads(lines[0]) != {"checkpoint_signature": self.fingerprint}:
                    raise ValueError(f"Checkpoint inputs or settings changed: {self.partial}")
                for line in lines[1:]:
                    row = json.loads(line)
                    row_id = row["id"]
                    if row_id in self.processed:
                        raise ValueError(f"Duplicate ID {row_id!r} in {self.partial}")
                    if row.get("_checkpoint_skipped") is True:
                        self.skipped.add(row_id)
                    else:
                        self.rows[row_id] = row
            self.file.seek(0, os.SEEK_END)
            return self
        except BaseException:
            if hasattr(self, "file"):
                self.file.close()
            self.lock.close()
            raise

    def _write(self, row):
        self.file.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        self.file.flush()
        os.fsync(self.file.fileno())

    def append(self, row):
        if row["id"] in self.processed:
            raise ValueError(f"Duplicate ID {row['id']!r} in {self.partial}")
        self._write(row)
        self.rows[row["id"]] = row

    @property
    def processed(self):
        return self.rows.keys() | self.skipped

    def skip(self, row_id):
        if row_id in self.processed:
            raise ValueError(f"Duplicate ID {row_id!r} in {self.partial}")
        self._write({"id": row_id, "_checkpoint_skipped": True})
        self.skipped.add(row_id)

    def publish(self):
        temporary = self.output.with_name(self.output.name + ".complete.tmp")
        with temporary.open("w", encoding="utf-8") as destination:
            for row in self.rows.values():
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, self.output)
        self.partial.unlink()

    def __exit__(self, exc_type, exc_value, traceback):
        self.file.close()
        self.lock.close()