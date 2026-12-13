import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cace.prepare import ARCHIVE, prepare


class Restore(unittest.TestCase):
    def test_D3(self):
        with tempfile.TemporaryDirectory() as root, patch("cace.prepare.download") as fetch:
            folder = Path(root)
            target = folder / ARCHIVE
            with self.assertRaises(FileNotFoundError):
                prepare(folder, True)
            fetch.assert_not_called()
            fetch.return_value = b"invalid"
            with self.assertRaises(ValueError):
                prepare(folder)
            self.assertFalse(target.exists())
            target.write_bytes(b"original")
            with self.assertRaises(ValueError):
                prepare(folder)
            self.assertEqual(target.read_bytes(), b"original")
            fetch.assert_called_once()
