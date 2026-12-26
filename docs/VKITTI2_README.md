# Virtual KITTI 2 geometry experiment

Separate dataset, separate outputs (`data/adapted/vkitti2/`), never merged into the nuScenes tables.

## Download

1. Register on the NAVER LABS Europe page of Virtual KITTI 2 (registration is required) and accept the licence.
2. Download the text ground-truth archive (it holds `extrinsic.txt`, `intrinsic.txt`, `bbox.txt`, `pose.txt`, `info.txt` per scene and variation) and, for images, the RGB archive.
3. Unpack so that the layout is `data/raw/vkitti2/Scene01/clone/extrinsic.txt`, `.../clone/frames/rgb/Camera_0/rgb_00000.jpg`, and so on.
4. Fill in `vkitti2.frame_rate_hz` in `configs/system_config.yaml` (and `vkitti2.image_size` if you do not unpack the images) from the dataset page. They are required values; the loader stops with a clear message while they are unset.

## Run

```
from src import adapt_vkitti2 as vk
manifest = vk.adapt_vkitti2(root, cfg, out_dir, scenes=["Scene01"], variation="clone")
summary = vk.oracle_comparison(out_dir, cfg, manifest["provenance"])
```
`manifest.json` records, per scene, which extrinsic direction (world-to-camera or its inverse), heading sign and position origin were selected, with the errors that led to the choice. Check that the mean box overlap in that record is close to 1; if it is not, one of the assumptions about the files does not hold.

## Synthetic fixture

`make_synthetic_vkitti2(root)` writes a small world in the same file formats (used by the tests). It is stamped synthetic and may only be converted into a folder below `synthetic_runs`.
