"""Guard compatibility with the archived shared solver dependencies."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.recordings import ARCHIVE, READERS, matches_source


class RecordingTests(unittest.TestCase):
    def test_known_sources_and_changed_data(self):
        root = Path(__file__).resolve().parents[2] / "experiments"
        for name in ARCHIVE:
            path = root / name
            study = "confirm" if "confirm-" in name else path.parent.name
            doc = json.loads(path.read_bytes())
            current = READERS[study]
            self.assertTrue(matches_source(path, doc, current))
            self.assertFalse(matches_source(path, doc, "unknown"))
            doc["metadata"]["revision"] = "modified"
            self.assertFalse(matches_source(path, doc, current))

    def test_exact_bytes_and_fresh_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d31" / "first.json"
            path.parent.mkdir()
            doc = {"metadata": {"source": "old"}}
            path.write_text(json.dumps(doc))
            self.assertFalse(matches_source(path, doc, READERS["d31"]))
            self.assertTrue(matches_source(path, doc, "old"))
