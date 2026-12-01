import os
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from config_loader import (
    DEFAULT_TEST_EXPERIMENT,
    EXPERIMENT_ENV_VAR,
    get_test_config,
    resolve_workers,
)
from mydataset import FolderDataset, TestTransform
from runtime import build_model, get_device, summarize_parameters, summarize_parameters_flops
from utils import (
    dice_binary_numpy, iou_binary_numpy, hd95_binary_numpy,
    save_eval_visuals, load_ckpt_flex, accuracy_binary_numpy,
    recall_binary_numpy, precision_binary_numpy, jaccard_binary_numpy, asd_binary_numpy
)

import argparse

# def get_args():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--ckpt_dir', type=str, default='glas', help='Name of Experiment')
#     return parser.parse_args()
# args = get_args()


@torch.no_grad()
def benchmark_inference_speed(model, input_size, device, warmup_iters=20, test_iters=100):
    model.eval()
    dev = torch.device(device)  
    dummy_input = torch.randn(*input_size, device=dev)
    is_cuda = (dev.type == "cuda")

    for _ in range(warmup_iters):
        _ = model(dummy_input)
    if is_cuda:
        torch.cuda.synchronize()

    start_time = time.perf_counter()
    for _ in range(test_iters):
        _ = model(dummy_input)
    if is_cuda:
        torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time

    avg_time_sec = total_time / test_iters
    time_ms = avg_time_sec * 1000.0
    fps = 1.0 / avg_time_sec
    return fps, time_ms


@torch.no_grad()
def run_test(model, loader, device, dice_thr=0.5, vis_dir=None, csv_path=None):
    model.eval()
    if vis_dir: os.makedirs(vis_dir, exist_ok=True)

    rows, dices, ious, hd95s = [], [], [], []
    accuracys, precisions, recalls = [], [], []
    jaccards, asds = [], []
    idx_global = 0

    dev = torch.device(device)  
    is_cuda = (dev.type == "cuda")
    total_infer_time = 0.0
    total_images = 0

    first_batch = next(iter(loader), None)
    if first_batch is not None:
        warm_inputs = first_batch[0].to(dev)
        for _ in range(5):
            _ = model(warm_inputs)
        if is_cuda:
            torch.cuda.synchronize()

    pbar = tqdm(loader)
    for inputs, targets, ids in pbar:
        case_ids = list(ids)
        inputs, targets = inputs.to(dev), targets.to(dev)

        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        logits = model(inputs)

        if is_cuda:
            torch.cuda.synchronize()
        total_infer_time += (time.perf_counter() - t0)

        probs = torch.sigmoid(logits)
        preds = (probs > dice_thr).float()

        B = inputs.size(0)
        total_images += B

        for b in range(B):
            gt = targets[b, 0].detach().cpu().numpy() > 0.5
            pr = preds[b, 0].detach().cpu().numpy() > 0.5

            dsc = dice_binary_numpy(pr, gt)
            iou = iou_binary_numpy(pr, gt)
            hd95 = hd95_binary_numpy(pr, gt)

            accuracy = accuracy_binary_numpy(pr, gt)
            recall = recall_binary_numpy(pr, gt)
            precision = precision_binary_numpy(pr, gt)

            jaccard = jaccard_binary_numpy(pr, gt)
            asd = asd_binary_numpy(pr, gt)

            dices.append(dsc)
            ious.append(iou)
            hd95s.append(hd95)

            accuracys.append(accuracy)
            recalls.append(recall)
            precisions.append(precision)

            jaccards.append(jaccard)
            asds.append(asd)

            rows.append({
                "id": case_ids[b],
                "dice": dsc,
                "iou": iou,
                "hd95": hd95,
                "accuracy": accuracy,
                "recall": recall,
                "precision": precision,
                "jaccard": jaccard,
                "asd": asd
            })
            if vis_dir is not None:
                save_eval_visuals(case_ids[b], inputs[b], logits[b], targets[b], vis_dir, thr=dice_thr)
            idx_global += 1

        valid_hd95s = [x for x in hd95s if np.isfinite(x)]
        valid_asds = [x for x in asds if np.isfinite(x)]
        cur_fps = total_images / total_infer_time if total_infer_time > 0 else 0.0
        pbar.set_postfix(
            mDice=f"{np.mean(dices):.4f}",
            mIoU=f"{np.mean(ious):.4f}",
            mHD95=f"{np.mean(valid_hd95s) if valid_hd95s else 0.0:.4f}",
            mASD=f"{np.mean(valid_asds) if valid_asds else 0.0:.4f}",
            FPS=f"{cur_fps:.2f}"
        )

    mean_dice = float(np.mean(dices)) if dices else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0
    finite_hd = [x for x in hd95s if np.isfinite(x)]
    mean_hd95 = float(np.mean(finite_hd)) if len(finite_hd) > 0 else float("inf")

    mean_accuracy = float(np.mean(accuracys)) if accuracys else 0.0
    mean_recall = float(np.mean(recalls)) if recalls else 0.0
    mean_precision = float(np.mean(precisions)) if precisions else 0.0

    mean_jaccard = float(np.mean(jaccards)) if jaccards else 0.0
    finite_asd = [x for x in asds if np.isfinite(x)]
    mean_asd = float(np.mean(finite_asd)) if len(finite_asd) > 0 else float("inf")

    mean_time_ms = (total_infer_time / total_images) * 1000.0 if total_images > 0 else 0.0
    mean_fps = (total_images / total_infer_time) if total_infer_time > 0 else 0.0

    if csv_path is not None:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "id", "dice", "jaccard", "iou", "hd95", "asd", "accuracy", "recall", "precision",
                "fps", "time_ms"
            ])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
            writer.writerow({
                "id": "MEAN",
                "dice": mean_dice,
                "jaccard": mean_jaccard,
                "iou": mean_iou,
                "hd95": mean_hd95,
                "asd": mean_asd,
                "accuracy": mean_accuracy,
                "recall": mean_recall,
                "precision": mean_precision,
                "fps": mean_fps,
                "time_ms": mean_time_ms
            })

    print("=" * 60)
    hd95_str = f"{mean_hd95:.4f}" if math.isfinite(mean_hd95) else "inf"
    asd_str = f"{mean_asd:.4f}" if math.isfinite(mean_asd) else "inf"
    print(f"Dice={mean_dice:.4f}  IoU={mean_iou:.4f}  HD95={hd95_str} "
          f"ASD={asd_str}  Accuracy={mean_accuracy:.4f}  "
          f"Recall={mean_recall:.4f}  Precision={mean_precision:.4f}")
    print(f"Dataset Inference Speed (batch_size={loader.batch_size}): "
          f"FPS={mean_fps:.2f}  Time={mean_time_ms:.2f} ms/img")
    print("=" * 60)


def main():
    experiment_name = os.environ.get(EXPERIMENT_ENV_VAR, DEFAULT_TEST_EXPERIMENT)
    config = get_test_config(experiment_name)

    save_root = Path(config.save_root) / f"{config.dataset.name}_dino_{config.model.dino_size}_test"
    print(f"Saving to: {save_root}")

    vis_dir = save_root / "vis"
    csv_path = save_root / "metrics.csv"

    device = get_device()
    model, backbone = build_model(config.model, device)

    load_ckpt_flex(model, config.ckpt_path, map_location=device)

    img_size = int(os.environ.get("DINO_IMG_SIZE", config.img_size or config.dataset.img_size))
    input_size = (1, 3, img_size, img_size)

    std_fps, std_time_ms = benchmark_inference_speed(model, input_size=input_size, device=device)

    total_params, backbone_params, other_params, total_flops = summarize_parameters_flops(
        model, backbone, input_size=input_size, device=device)

    print(f"Testing experiment: {config.name}")
    print(f"Dataset: {config.dataset.data_dir}")
    print(f"Checkpoint: {config.ckpt_path}")

    print("=" * 60)
    print(f"Model Complexity & Parameter Counts:")
    print(f"  - Input Resolution : {img_size}x{img_size}")
    print(f"  - Backbone (DINOv3): {backbone_params / 1e6:>8.2f} M")
    print(f"  - Other (Decoder)  : {other_params / 1e6:>8.2f} M")
    print(f"  - Total Parameters : {total_params / 1e6:>8.2f} M")
    print(f"  - Total FLOPs      : {total_flops / 1e9:>8.2f} GFLOPs")
    print(f"  - Inference Speed  : {std_fps:>8.2f} FPS ({std_time_ms:.2f} ms/img, BS=1)")
    print("=" * 60)

    test_dataset = FolderDataset(
        root=config.dataset.data_dir,
        split="test",
        transform=TestTransform(img_size=(img_size, img_size))
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=resolve_workers(config.num_workers),
    )

    run_test(
        model, test_loader, device,
        dice_thr=config.dice_thr,
        vis_dir=str(vis_dir),
        csv_path=str(csv_path),
    )


if __name__ == "__main__":
    main()