import unittest

from PIL import Image

from vlm_grounding.geometry import (
    aspect_preserving_crop_window,
    crop_image,
    flip_box,
    giou,
    iou,
    relation,
    restore_box,
    valid_box,
)


class GeometryTests(unittest.TestCase):
    def test_validity_and_invalid_overlap(self):
        full = [0, 0, 1000, 1000]
        self.assertTrue(valid_box(full))
        self.assertTrue(valid_box([0.25, 0, 20, 2]))
        for bad in (
            None,
            [],
            "0123",
            [True, 0, 2, 2],
            [0, 0, 0, 3],
            [0, 2, 3, 1],
            [-1, 0, 1, 1],
            [0, 0, 1001, 1],
            [0, 0, 1, float("nan")],
            [0, 0, float("inf"), 1],
            [0, 0, 10**400, 1],
        ):
            with self.subTest(bad=bad):
                self.assertFalse(valid_box(bad))
                self.assertEqual(iou(full, bad), 0)
                self.assertEqual(giou(bad, full), 0)
                self.assertIsNone(relation(full, bad))
                with self.assertRaises(ValueError):
                    flip_box(bad)

    def test_relation_uses_centers_and_flip_keeps_roles(self):
        a, b = [0, 0, 900, 50], [100, 0, 200, 100]
        self.assertEqual(relation(a, b), "right")
        self.assertEqual(relation(flip_box(a), flip_box(b)), "left")
        self.assertEqual(flip_box(b), [800, 0, 900, 100])
        self.assertIsNone(relation(a, [400, 0, 500, 100]))

    def test_generalized_overlap_uses_enclosing_rectangle(self):
        a = [0, 0, 2, 2]
        for b, overlap, generalized in (
            (a, 1, 1),
            ([1, 1, 3, 3], 1 / 7, 1 / 7 - 2 / 9),
            ([0, 0, 1, 1], 0.25, 0.25),
            ([2, 0, 4, 2], 0, 0),
            ([4, 0, 6, 2], 0, -1 / 3),
        ):
            with self.subTest(b=b):
                self.assertAlmostEqual(iou(a, b), overlap)
                self.assertAlmostEqual(giou(a, b), generalized)
                self.assertAlmostEqual(giou(flip_box(b), flip_box(a)), generalized)


class CropTests(unittest.TestCase):
    def test_shift_at_boundary_instead_of_clipping_square(self):
        crop = aspect_preserving_crop_window([950, 0, 1000, 100], 800, 400)
        self.assertEqual(crop, (608, 0, 800, 192))
        self.assertEqual(restore_box([0, 0, 1000, 1000], crop, 800, 400), [760, 0, 1000, 480])

    def test_panorama_and_portrait_stay_unsquashed(self):
        for size, expected in [((800, 200), (384, 96)), ((200, 800), (96, 384))]:
            with self.subTest(size=size):
                full = [0, 0, 1000, 1000]
                crop = aspect_preserving_crop_window(full, *size)
                self.assertEqual(crop, (0, 0, *size))
                self.assertEqual(crop_image(Image.new("RGB", size), crop, 384).size, expected)
                self.assertEqual(restore_box(full, crop, *size), full)

    def test_centered_crop_uses_pixel_scale_not_normalized_scale(self):
        self.assertEqual(
            aspect_preserving_crop_window([450, 450, 550, 550], 1000, 400), (350, 50, 650, 350)
        )

    def test_fractional_restoration_uses_each_axis_without_rounding(self):
        restored = restore_box([1, 125, 999, 875], (1, 2, 4, 6), 7, 8)
        for value, exact in zip(restored, [1003 / 7, 312.5, 3997 / 7, 687.5], strict=True):
            self.assertAlmostEqual(value, exact)

    def test_subpixel_target_included(self):
        self.assertEqual(
            aspect_preserving_crop_window([199, 0, 201, 100], 10, 10, scale=1, min_side=1),
            (1, 0, 3, 2),
        )

    def test_invalid_image_crop_or_scale(self):
        box = [0, 0, 1, 1]
        for args in ((box, 0, 10), (box, 10, -1), (None, 10, 10), (box, True, 20)):
            with self.assertRaises(ValueError):
                aspect_preserving_crop_window(*args)
        for kw in ({"scale": 0.1}, {"min_side": 0}, {"scale": float("inf")}):
            with self.assertRaises(ValueError):
                aspect_preserving_crop_window(box, 10, 20, **kw)
        for crop in ((0, 0, 11, 10), (1, 1, 1, 2), (0, -1, 2, 2)):
            with self.assertRaises(ValueError):
                restore_box(box, crop, 10, 10)
        self.assertIsNone(restore_box(None, (0, 0, 10, 10), 10, 10))
