import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock



class OfflineCliTests(unittest.TestCase):
    def test_render_errors_offline_without_asking_for_credentials(self):
        env = dict(os.environ)
        env.pop("EGO_ANNO_API_KEY", None)
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.run([
                sys.executable, "-m", "ego_anno", "render", "--result", directory + "/missing.json",
                "--inputs", directory, "-o", directory + "/preview.mp4",
            ], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
        self.assertEqual(process.returncode, 1)
        self.assertIn("Error:", process.stderr)
        self.assertNotIn("API key:", process.stderr + process.stdout)
        self.assertNotIn("Traceback", process.stderr)



if __name__ == "__main__":
    unittest.main()
