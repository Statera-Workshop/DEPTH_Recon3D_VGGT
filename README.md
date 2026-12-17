# DEPTH_Recon3D_VGGT

**Phase 2 item `VGGT` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled FL36 data; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| VGGT | M02 state_spatial.reconstruction_3d (depth output checked) | none here (public pretrained weights) | inference only | pass | 0.868 (1 seed) |

## Method

VGGT (facebook/VGGT-1B) predicts depth for one image; the prediction is resized to the full image and compared with the projected LiDAR depth after per-image median scaling (AbsRel, delta1 < 1.25); models that claim metric depth also report the unscaled AbsRel. Reference: a constant (median LiDAR) depth per image. Run in a separate environment (p2_3d) with torch 2.5.1 pinned.

Paper: Wang et al., VGGT: Visual Geometry Grounded Transformer, CVPR 2025 (arXiv:2503.11651)

## Results (KITTI Object image_2, 200 images of the KITTI_5k test split (seed 777); ground truth = LiDAR points projected with the KITTI calibration, 1-80 m)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| depth_vggt | 777 | pass | delta1_medscaled_KITTI5k | 0.868 | - -> - | 0.17 | absrel=0.116, d1=0.868, const_d1=0.285, inverted_images=0, sec_per_image=0.129, peak_vram_gb=6.580 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
$CONDA_PREFIX/../p2_3d/bin/python depth_infer.py --model vggt --hf facebook/VGGT-1B --item VGGT --name depth_vggt
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- FL36 is synthetic and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
