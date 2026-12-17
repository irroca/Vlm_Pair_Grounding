import base64
import tempfile
import unittest
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path

from PIL import Image

from vlm_grounding.viz.gallery import render_gallery


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags = []
        self.text = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)

    def elements(self, name):
        return [attrs for tag, attrs in self.tags if tag == name]


class GalleryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "case.png"
        Image.frombytes("RGB", (2, 1), b"abcdef").save(self.path)
        self.case = {
            "id": 42,
            "image": self.path,
            "group": "near",
            "gt_a": [10, 20, 200, 270],
            "pred_a": [0, 0, 100, 100],
            "pred_b": None,
        }

    def test_self_contained_overlay_and_mirrored_pixels(self):
        page = Page(render_gallery([{**self.case, "flip": True}]))
        image = page.elements("img")[0]
        self.assertTrue(image["src"].startswith("data:image/png;base64,"))
        with Image.open(BytesIO(base64.b64decode(image["src"].split(",")[1]))) as decoded:
            self.assertEqual(decoded.tobytes(), b"defabc")
        self.assertEqual(page.elements("svg")[0]["viewbox"], "0 0 1000 1000")
        boxes = page.elements("rect")
        self.assertEqual(len(boxes), 2)
        self.assertEqual(
            [boxes[0][k] for k in ("x", "y", "width", "height")], ["10", "20", "190", "250"]
        )
        self.assertNotEqual(boxes[0]["class"], boxes[1]["class"])

    def test_untrusted_text_is_inert(self):
        payload = '</script><img src=x onerror="bad()"> & <zoom>'
        page = Page(
            render_gallery(
                [{**self.case, "raw": payload, "group": payload, "id": payload}], title=payload
            )
        )
        self.assertIn(payload, page.text)
        self.assertEqual(len(page.elements("img")), 1)
        self.assertEqual(len(page.elements("script")), 1)
        self.assertFalse(page.elements("zoom"))

    def test_group_filter_and_single_target(self):
        other = {
            "id": "X",
            "group": "far",
            "image": self.path,
            "gt": [0, 0, 10, 10],
            "pred": [0, 0, 0, 2],
        }
        page = Page(render_gallery([self.case, other]))
        self.assertEqual({a["data-group"] for a in page.elements("article")}, {"near", "far"})
        self.assertEqual({a["value"] for a in page.elements("option")}, {"", "near", "far"})
        self.assertEqual(len(page.elements("rect")), 3)
        self.assertIn("search", [a["type"] for a in page.elements("input")])
        self.assertEqual(len(page.elements("details")), 2)

    def test_empty_gallery_is_browsable(self):
        self.assertFalse(Page(render_gallery([])).elements("article"))
