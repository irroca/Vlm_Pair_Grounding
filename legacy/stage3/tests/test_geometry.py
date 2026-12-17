import unittest

from stage3.geometry import fuse, measures
from task import flip_box, score, target, view


class GeometryTests(unittest.TestCase):
    def test_horizontal_and_role_consistency(self):
        a = [100, 250, 300, 500]
        self.assertEqual(fuse(a, flip_box(a)), a)
        self.assertIsNone(fuse(a, None))
        self.assertEqual(fuse(a, [710, 260, 890, 490]), [105, 255, 295, 495])

    def test_fusion_degenerate_case(self):
        rows = []
        for f in (False, True):
            r = view(
                {"id": 9, "gt_a": [0, 0, 100, 300], "gt_b": [900, 0, 1000, 400]}, f
            )
            rows.append(score(r, "grounded", target(r)))
        data = measures(rows)
        self.assertTrue(data["fusion_joint"].all())
        rows[0] = score(rows[0], "grounded", "")
        data = measures(rows)
        self.assertEqual(data["raw_joint"].tolist(), [0.0, 1.0])
        self.assertTrue(data["fusion_unreadable"].all())
        self.assertFalse(data["fusion_joint"].any())
