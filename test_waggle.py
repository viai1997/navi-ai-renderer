import copy
import unittest

from PIL import Image, ImageFont

import waggle


class WaggleTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "voice": "voice.mp3",
            "beat_ends": list(range(1, 15)),
            "global": [{"type": "icon"}],
            "beats": [
                {"text": cue.upper(), "props": [{"type": "icon"}]}
                for cue in waggle.CUES
            ],
        }

    def test_preserves_text_voice_and_timing(self):
        old = copy.deepcopy(self.spec)
        self.assertTrue(waggle.prepare(self.spec))
        for key in ("voice", "beat_ends"):
            self.assertEqual(self.spec[key], old[key])
        self.assertEqual(self.spec["global"], [])
        for before, after in zip(old["beats"], self.spec["beats"]):
            self.assertEqual(before["text"], after["text"])
            self.assertFalse(after["props"])

    def test_other_jobs_untouched(self):
        for mode in ("wide", "bg3d", "dump3d", "missing", "wrong"):
            spec = copy.deepcopy(self.spec)
            if mode == "missing":
                spec["beats"].pop()
            elif mode == "wrong":
                spec["beats"][1]["text"] = "Why does it rain?"
            elif mode != "wide":
                spec[mode] = True
            old = copy.deepcopy(spec)
            self.assertFalse(waggle.prepare(spec, wide=mode == "wide"))
            self.assertEqual(spec, old)

    def test_forward_runs_and_alternate_returns(self):
        for start in (0, 1):
            self.assertGreater(waggle.path(start)[1], waggle.path(start + 0.44)[1])
        self.assertGreater(waggle.path(0.72)[0], 0)
        self.assertLess(waggle.path(1.72)[0], 0)
        self.assertEqual(waggle.path(0), waggle.path(2))

    def test_all_beats_render(self):
        for i in range(len(waggle.CUES)):
            im = Image.new("RGBA", (1080, 1920))
            waggle.paint(im, i, 0.35, 2, lambda size: ImageFont.load_default(size))
            self.assertEqual(im.getpixel((540, 730))[3], 255)


if __name__ == "__main__":
    unittest.main()
