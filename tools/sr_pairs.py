"""Make 2x TinySR training/evaluation pairs from opaque scene PNGs."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np


def build(root: Path, output: Path, test_sources: set[str]):
    root, output = root.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(root):
        raise ValueError("use a new output directory outside the input tree")
    scenes = {}
    for scene in sorted(root.iterdir()):
        if scene.is_dir():
            frames = sorted(p for p in scene.rglob("*.png") if not p.name.endswith("_mask.png"))
            if frames:
                scenes[scene.name] = frames
    if not test_sources or not test_sources < scenes.keys():
        raise ValueError("choose existing test sources and leave at least one source for training")

    output.parent.mkdir(parents=True, exist_ok=True)
    seen, pairs = {}, []
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        for source, paths in scenes.items():
            split = "test" if source in test_sources else "train"
            (folder / split).mkdir(exist_ok=True)
            for path in paths:
                hr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if hr is None or hr.dtype != np.uint8 or hr.ndim != 3 or hr.shape[2] not in (3, 4):
                    raise ValueError(f"{path}: need an 8-bit RGB or RGBA PNG")
                if hr.shape[2] == 4 and not np.all(hr[:, :, 3] == 255):
                    raise ValueError(f"{path}: composite transparency before downsampling")
                hr = np.ascontiguousarray(hr[:, :, :3])
                h, w = hr.shape[:2]
                if h % 2 or w % 2:
                    raise ValueError(f"{path}: width and height must be even")
                digest = hashlib.sha256(hr).hexdigest()
                if digest in seen:
                    if seen[digest] != split:
                        raise ValueError(f"{path}: identical pixels in both splits")
                    continue
                seen[digest] = split
                lr = cv2.resize(hr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                pair = {"source": path.relative_to(root).as_posix(), "split": split}
                for name, pixels in (("hr", hr), ("lr", lr)):
                    pair[name] = f"{split}/{len(pairs):06d}_{name}.png"
                    if not cv2.imwrite(str(folder / pair[name]), pixels):
                        raise OSError(f"cannot write {pair[name]}")
                pairs.append(pair)
        manifest = {"scale": 2, "downsample": "area", "pairs": pairs}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
        folder.rename(output)
    print(f"{len(pairs)} pairs ({sum(p['split'] == 'test' for p in pairs)} test)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="one subdirectory per scene or source video")
    parser.add_argument("output", type=Path)
    parser.add_argument("--test-source", action="append", required=True, help="held-out subdirectory (repeatable)")
    args = parser.parse_args()
    build(args.root, args.output, set(args.test_source))
