import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.build_notebook import ROOT, build


class RepositoryTests(unittest.TestCase):
    def test_notebook_matches_sources(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "v9.ipynb"
            build(output)
            expected = ROOT / "notebooks" / "kaggle_v9.ipynb"
            self.assertEqual(json.loads(output.read_text(encoding="utf8")),
                             json.loads(expected.read_text(encoding="utf8")))

    def test_local_links(self):
        for doc in [ROOT / "README.md", *ROOT.glob("docs/**/*.md")]:
            for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf8")):
                if "://" not in link:
                    with self.subTest(doc=doc.name, link=link):
                        self.assertTrue((doc.parent / link.split("#")[0]).exists())
