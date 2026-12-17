import unittest

from vlm_grounding.parsing import extract_box, parse, parse_action, parse_json


class ParsingTests(unittest.TestCase):
    raw = '{"A":[0,1,2,3],"B":[4,5,6,7],"answer":"left"}'

    def test_grounded_strict_and_direct(self):
        self.assertEqual(parse(self.raw), ("left", [0, 1, 2, 3], [4, 5, 6, 7], True))
        self.assertEqual(parse("RIGHT!", "blind"), ("right", None, None, True))
        self.assertIsNone(parse("left or right", "direct")[0])
        with self.assertRaises(ValueError):
            parse("left", "unknown")

    def test_lenient_recovers_fields_without_strict_credit(self):
        for text in (
            f"```json\n{self.raw}\n```",
            self.raw.replace("left", "LEFT"),
            self.raw.replace("0,1", "0.0,1"),
            '{"answer":"left","A":[0,1,2,3],"B":[4,5,6,7]}',
        ):
            self.assertEqual(parse(text), ("left", [0, 1, 2, 3], [4, 5, 6, 7], False))
        self.assertEqual(
            parse(self.raw.replace("0,1", "false,1")), ("left", None, [4, 5, 6, 7], False)
        )
        self.assertFalse(parse(self.raw.replace("4,5,6,7", "0,1,2,3"))[-1])

    def test_fail_closed_on_ambiguity(self):
        for raw in (
            '{"A":null,' + self.raw[1:],
            self.raw + self.raw,
            self.raw + "!",
            "[]",
            '{"extra":0,' + self.raw[1:],
            self.raw.replace("0,1", "NaN,1"),
        ):
            self.assertEqual(parse(raw), (None, None, None, False))
        for raw in ('{"a":{"x":1,"x":2}}', "[Infinity]", "[1e999]", "```json\n{}\n```"):
            with self.assertRaises(ValueError):
                parse_json(raw)
        self.assertEqual(parse_json("```JSON\n[1]\n```", strict=False), [1])

    def test_single_box_only(self):
        for text in (
            "[1,2,3,4]",
            '{"bbox_2d":[1,2,3,4],"label":"cat"}',
            "<answer>[1,2,3,4]</answer>",
        ):
            self.assertEqual(extract_box(text), [1, 2, 3, 4])
        for text in (
            "[1,2,3,4] [2,3,4,5]",
            "[0,0,1001,2]",
            "[1,1,1,2]",
            '{"box":[1,2,3,4],"box":[2,3,4,5]}',
            '{"box":[1,2,3,4],"bbox":[2,3,4,5]}',
        ):
            self.assertIsNone(extract_box(text))

    def test_zoom_and_final_answer_are_distinct_turns(self):
        for text in (
            '<zoom bbox="[1,2,3,4]"/>',
            '<zoom box="[1,2,3,4]">',
            "<zoom>[1,2,3,4]</zoom>",
        ):
            self.assertEqual(parse_action(text), ("zoom", [1, 2, 3, 4]))
        self.assertEqual(parse_action("<answer> left </answer>"), ("answer", "left"))
        self.assertEqual(parse_action("<answer>[1,2,3,4]</answer>"), ("answer", [1, 2, 3, 4]))

    def test_reject_multiple_or_malformed_actions(self):
        for raw in (
            '<zoom bbox="[1,2,3,4]" box="[1,2,3,4]"/>',
            "<zoom>[0,0,0,1]</zoom>",
            "<answer>x</answer><zoom>[1,2,3,4]</zoom>",
            "<answer> </answer>",
            "<answer>x</answer><answer>y</answer>",
            "<answer>[0,0,0,1]</answer>",
            '<answer>{"box":[1,2,3,4],"box":[1,2,3,4]}</answer>',
            "x <answer>y</answer>",
        ):
            self.assertIsNone(parse_action(raw), raw)

    def test_single_qwen_detection_and_no_implicit_selection(self):
        cat = '{"bbox_2d":[1,2,3,4],"label":"cat"}'
        self.assertEqual(extract_box(f"[{cat}]"), [1, 2, 3, 4])
        self.assertIsNone(extract_box(f"[{cat},{cat}]"))
