import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from sr_pairs import build


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "src"
        self.test = self.src / "pan"
        self.train = self.src / "zoom"
        self.test.mkdir(parents=True)
        self.train.mkdir()
        self.frame = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
        for scene, image in ((self.test, self.frame), (self.train, 255 - self.frame)):
            cv2.imwrite(str(scene / "1.png"), image)

    def test_repeatable_split_and_matching_pixels(self):
        cv2.imwrite(str(self.test / "2.png"), np.flip(self.frame, 1))
        cv2.imwrite(str(self.test / "3.png"), self.frame)
        cv2.imwrite(str(self.test / "3_mask.png"), self.frame[:, :, 0])
        one, two = self.root / "one", self.root / "two"
        build(self.src, one, {"pan"})
        build(self.src, two, {"pan"})
        for path in one.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (two / path.relative_to(one)).read_bytes())
        pairs = json.loads((one / "manifest.json").read_text())["pairs"]
        self.assertEqual([p["split"] for p in pairs], ["test", "test", "train"])
        hr = cv2.imread(str(one / pairs[0]["hr"]))
        lr = cv2.imread(str(one / pairs[0]["lr"]))
        np.testing.assert_array_equal(hr, self.frame)
        np.testing.assert_array_equal(lr, cv2.resize(hr, (6, 4), interpolation=cv2.INTER_AREA))

    def test_compression_only_changes_low_resolution_input(self):
        out = self.root / "compressed"
        with self.assertRaises(ValueError):
            build(self.src, out, {"pan"}, 101)
        build(self.src, out, {"pan"}, 40)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(manifest["jpeg_quality"], 40)
        item = manifest["pairs"][0]
        np.testing.assert_array_equal(cv2.imread(str(out / item["hr"])), self.frame)
        clean = cv2.resize(self.frame, (6, 4), interpolation=cv2.INTER_AREA)
        self.assertFalse(np.array_equal(clean, cv2.imread(str(out / item["lr"]))))

    def test_rejects_leaks_and_bad_splits_without_publishing(self):
        out = self.root / "pairs"
        for invalid in (set(), {"missing"}, {"pan", "zoom"}):
            with self.assertRaises(ValueError):
                build(self.src, out, invalid)
        cv2.imwrite(str(self.train / "1.png"), self.frame)
        with self.assertRaisesRegex(ValueError, "both splits"):
            build(self.src, out, {"pan"})
        self.assertFalse(out.exists())

    def test_rejects_odd_sizes_and_nonopaque_images(self):
        out = self.root / "pairs"
        for bad in (self.frame[:-1], np.zeros((8, 12, 4), np.uint8)):
            cv2.imwrite(str(self.test / "1.png"), bad)
            with self.assertRaises(ValueError):
                build(self.src, out, {"pan"})
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
