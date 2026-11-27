"""Offline publication checks. No models, network requests or GPU calls."""

import hashlib, json, unittest
from pathlib import Path
from html.parser import HTMLParser

ROOT = Path(__file__).absolute().parents[1]


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        for key in ["src", "poster", "href"]:
            if key in d:
                self.urls.append(d[key])


class PublicSiteTests(unittest.TestCase):
    def test_all_local_links_resolve_under_site(self):
        page = Assets()
        page.feed((ROOT / "site/index.html").read_text())
        for url in page.urls:
            if url.startswith(("https://", "#", "data:")):
                continue
            path = (ROOT / "site" / url).resolve()
            self.assertTrue(path.is_relative_to((ROOT / "site").resolve()), url)
            self.assertTrue(path.is_file(), url)

    def test_six_real_video_files_match_manifest(self):
        d = json.loads((ROOT / "site/media-manifest.json").read_text())
        self.assertEqual(len(d["videos"]), 6)
        self.assertTrue(d["not_live_execution"])
        for c in d["videos"]:
            b = (ROOT / "site" / c["video"]).read_bytes()
            self.assertEqual(hashlib.sha256(b).hexdigest(), c["published_sha256"])
            self.assertEqual(b[4:8], b"ftyp")
            self.assertLess(b.find(b"moov"), b.find(b"mdat"))
            self.assertEqual(c["speed"], 1)
            self.assertFalse(c["audio"])
            self.assertTrue((ROOT / "site" / c["poster"]).is_file())

    def test_record_and_policy_provenance_are_portable(self):
        record = json.loads((ROOT / "site/basketball-record.json").read_text())
        packaged = json.loads(
            (ROOT / "src/microduck_lab/data/basketball_run.json").read_text()
        )
        self.assertEqual(record, packaged)
        self.assertEqual(
            record["summary"],
            json.loads((ROOT / "docs/gpu-acceptance-summary.json").read_text()),
        )
        self.assertTrue(record["not_a_live_run"])
        self.assertFalse(record["new_training"])
        for video in json.loads((ROOT / "site/media-manifest.json").read_text())[
            "videos"
        ]:
            for policy in video["policies"]:
                self.assertRegex(policy["revision"], r"^[a-f0-9]{40}$")
                self.assertRegex(policy["sha256"], r"^[a-f0-9]{64}$")
                self.assertTrue(policy["repository"].startswith("https://"))

    def test_public_client_has_no_private_backend(self):
        for p in [
            ROOT / "site/index.html",
            ROOT / "site/app.js",
            ROOT / "site/media-manifest.json",
        ]:
            s = p.read_text()
            for forbidden in [
                "/api/runs",
                "access.token",
                "Bearer ",
                "/Users/",
                "127.0.0.1",
                "localhost",
            ]:
                self.assertNotIn(forbidden, s, p.name)
        self.assertIn(
            "https://github.com/jmtan25/microduck-agent-rl-lab",
            (ROOT / "site/index.html").read_text(),
        )

    def test_site_contains_scope_and_real_acceptance(self):
        s = (ROOT / "site/index.html").read_text()
        for text in [
            "128 / 128",
            "仿真回放",
            "只有篮球附带可连接 GPU 的训练适配器",
            "不是当时的屏幕录像",
        ]:
            self.assertIn(text, s)
        self.assertIn("path: site", (ROOT / ".github/workflows/pages.yml").read_text())


if __name__ == "__main__":
    unittest.main()
