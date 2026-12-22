"""
S-inference of Phase 2 depth / 3D-reconstruction models (02_Advanced_Depth_and_3D_Reconstruction) on KITTI.

Data: KITTI Object training images (image_2) of the KITTI_5k test split (seed 777; 200 images, seeded choice),
ground truth = LiDAR points projected with the KITTI calibration (Tr_velo_to_cam, R0_rect, P2), 1-80 m.
Models (public weights, environment p2_3d so the main environment is not touched):
  da3      Depth Anything 3 (depth_anything_3 package; DA3-BASE relative, DA3METRIC-LARGE metric)
  moge     MoGe-2 (moge package, Ruicheng/moge-2-vitl-normal, metric point map -> depth)
  dust3r   DUSt3R ViT-L 512 DPT (naver/mast3r repo with its dust3r submodule; the image paired with itself,
           depth = z of the view-1 point map, as in the DUSt3R single-image demo)
  mast3r   MASt3R ViT-L 512 metric (same pairing)
  vggt     VGGT-1B (vggt package, single frame, depth head, bf16)
The prediction is resized to the full image and compared at the LiDAR pixels. Scale-free metrics (median scaling
per image): AbsRel, delta1 (< 1.25). Models that claim metric depth also report the unscaled AbsRel. If a model
returns inverse depth (negative correlation with the LiDAR depth) it is inverted first (recorded).
Reference: a constant depth (median of the LiDAR depth) per image. Pass: finite output on every image and
delta1 >= reference + 0.10.
"""

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import p2common as P

KITTI = Path(os.environ.get("P2_KITTI", Path.home() / "Physical_AI" / "datasets" / "KITTI_Object" / "training"))
EXT = Path(os.environ.get("P2_EXT", P.P2_ROOT / "ext"))


def split_ids(n, seed=777):
    cands = sorted(glob.glob(str(Path.home() / "Physical_AI" / "repos" / "*" / "data_splits" / "KITTI_5k" / "test.txt")))
    if cands:
        ids = [x.strip() for x in open(cands[0]) if x.strip()]
        src = cands[0]
    else:
        ids = sorted(p.stem for p in (KITTI / "image_2").glob("*.png"))
        src = "all image_2"
    rng = np.random.RandomState(seed)
    return sorted(rng.choice(ids, min(n, len(ids)), replace=False).tolist()), src


def calib(i):
    c = {}
    for line in open(KITTI / "calib" / f"{i}.txt"):
        if ":" in line:
            k, v = line.split(":", 1)
            c[k.strip()] = np.array([float(x) for x in v.split()])
    P2 = c["P2"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = c["R0_rect"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3, :4] = c["Tr_velo_to_cam"].reshape(3, 4)
    return P2, R0, Tr


def lidar_depth(i, h, w):
    pts = np.fromfile(KITTI / "velodyne" / f"{i}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
    P2, R0, Tr = calib(i)
    X = np.hstack([pts, np.ones((len(pts), 1))]).T
    cam = R0 @ Tr @ X
    z = cam[2]
    uvw = P2 @ cam
    u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
    k = (z > 1) & (z < 80) & (u >= 0) & (u < w - 0.5) & (v >= 0) & (v < h - 0.5)
    return np.round(u[k]).astype(int), np.round(v[k]).astype(int), z[k], P2[0, 0]


def metrics(pred, u, v, z, metric_model):
    d = pred[v, u].astype(np.float64)
    ok = np.isfinite(d) & (d > 0)
    if ok.sum() < 50:
        return None
    d, g = d[ok], z[ok]
    inverted = False
    if np.corrcoef(d, g)[0, 1] < 0:
        d, inverted = 1.0 / d, True
    s = np.median(g) / np.median(d)
    ds = d * s
    out = {"absrel": float(np.mean(np.abs(ds - g) / g)), "d1": float(np.mean(np.maximum(ds / g, g / ds) < 1.25)),
           "inverted": inverted}
    c = np.full_like(g, np.median(g))
    out["const_d1"] = float(np.mean(np.maximum(c / g, g / c) < 1.25))
    if metric_model and not inverted:
        out["absrel_metric"] = float(np.mean(np.abs(d - g) / g))
    return out


# ----------------------------------------------------------------------------- back-ends (each returns fn(img_rgb, fx) -> depth HxW)
def be_da3(hf, dev):
    from depth_anything_3.api import DepthAnything3
    m = DepthAnything3.from_pretrained(hf).to(dev).eval()
    metric = "METRIC" in hf.upper()

    def f(img, fx):
        try:
            pr = m.inference([img])
        except TypeError:
            pr = m.inference(image=[img])
        d = np.asarray(pr.depth)[0].astype(np.float32)
        if metric:                       # DA3-Metric: metric depth = focal * output / 300 (focal of the processed image)
            d = d * (fx * d.shape[1] / img.shape[1]) / 300.0
        return d
    return f, metric


def be_moge(hf, dev):
    try:
        from moge.model.v2 import MoGeModel
    except ImportError:
        from moge.model.v1 import MoGeModel
    m, err = None, None
    for rid in [hf, "microsoft/moge-2-vitl-normal", "microsoft/moge-2-vitl", "microsoft/moge-2-vitb-normal"]:   # Ruicheng/* emptied (moved to microsoft/, weights CC BY-NC-SA 4.0)
        try:
            m = MoGeModel.from_pretrained(rid).to(dev).eval()
            print("MoGe weights:", rid)
            break
        except Exception as e:      # noqa: BLE001  (404 for a file name of another MoGe version)
            err = e
    if m is None:
        raise err

    def f(img, fx):
        x = torch.from_numpy(img).float().div(255).permute(2, 0, 1).to(dev)
        with torch.no_grad():
            out = m.infer(x)
        d = out["depth"].float().cpu().numpy()
        d[~np.isfinite(d)] = np.nan
        return d
    return f, True


def be_croco(kind, hf, dev):
    root = EXT / "mast3r"
    for p in (root, root / "dust3r", root / "dust3r" / "croco"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from dust3r.inference import inference
    if kind == "dust3r":
        from dust3r.model import AsymmetricCroCo3DStereo as M
    else:
        from mast3r.model import AsymmetricMASt3R as M
    m = M.from_pretrained(hf).to(dev).eval()

    def f(img, fx):
        H, W = 160, 512
        x = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(x).float().div(255).sub(0.5).div(0.5).permute(2, 0, 1)[None]
        v1 = dict(img=t, true_shape=np.int32([[H, W]]), idx=0, instance="0")
        v2 = dict(img=t.clone(), true_shape=np.int32([[H, W]]), idx=1, instance="1")
        out = inference([(v1, v2)], m, dev, batch_size=1, verbose=False)
        return out["pred1"]["pts3d"][0, ..., 2].float().cpu().numpy()
    return f, kind == "mast3r"


def be_vggt(hf, dev):
    from vggt.models.vggt import VGGT
    m = VGGT.from_pretrained(hf).to(dev).eval()
    dt = torch.bfloat16 if dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    def f(img, fx):
        H, W = 154, 518
        x = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(x).float().div(255).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=dev.type == "cuda"):
            pr = m(t)
        return pr["depth"].float().reshape(H, W).cpu().numpy()
    return f, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["da3", "moge", "dust3r", "mast3r", "vggt"])
    ap.add_argument("--hf", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--images", type=int, default=200)
    a = ap.parse_args()

    def body(job):
        if not (KITTI / "velodyne").is_dir():
            raise FileNotFoundError(str(KITTI / "velodyne"))
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            if a.model == "da3":
                fn, metric = be_da3(a.hf, dev)
            elif a.model == "moge":
                fn, metric = be_moge(a.hf, dev)
            elif a.model in ("dust3r", "mast3r"):
                fn, metric = be_croco(a.model, a.hf, dev)
            else:
                fn, metric = be_vggt(a.hf, dev)
        except Exception as e:      # noqa: BLE001
            job.extra(item=a.item, error=f"{type(e).__name__}: {str(e)[:300]}", python=sys.executable)
            job.finish(None, "blocked", "install_or_load")
            return
        ids, src = split_ids(a.images)
        rows, bad, t0 = [], 0, time.time()
        for k, i in enumerate(ids):
            img = cv2.cvtColor(cv2.imread(str(KITTI / "image_2" / f"{i}.png")), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            u, v, z, fx = lidar_depth(i, h, w)
            d = fn(img, fx)
            d = cv2.resize(np.nan_to_num(d, nan=0.0).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            m = metrics(d, u, v, z, metric)
            if m is None:
                bad += 1
                continue
            rows.append(m)
            if k % 50 == 0:
                print(f"{k}/{len(ids)} {(time.time() - t0) / 60:.1f} min", flush=True)
        if not rows:
            job.finish(None, "fail", "no_valid_output")
            return
        agg = {k: float(np.mean([r[k] for r in rows])) for k in ("absrel", "d1", "const_d1")}
        if metric:
            vals = [r["absrel_metric"] for r in rows if "absrel_metric" in r]
            agg["absrel_metric"] = float(np.mean(vals)) if vals else None
        if torch.cuda.is_available():
            agg["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
        job.extra(item=a.item, hf=a.hf, split=src.replace(str(Path.home()), "~"), images=len(ids), invalid_images=bad,
                  inverted_images=int(sum(r["inverted"] for r in rows)), sec_per_image=round((time.time() - t0) / len(ids), 3),
                  **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in agg.items()})
        job.res["criteria"]["metric_min"] = round(agg["const_d1"] + 0.10, 4)
        if bad:
            job.finish(agg["d1"], "fail", f"non_finite_output_on_{bad}_images")
            return
        job.finish(agg["d1"])

    P.run_guarded(lambda: P.Job(a.name, "DEPTH", "S-infer", "delta1_medscaled_KITTI5k", baseline=None, criteria={}), body)


if __name__ == "__main__":
    main()
