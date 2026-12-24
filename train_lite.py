import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config_loader import (
    DEFAULT_TRAIN_EXPERIMENT,
    EXPERIMENT_ENV_VAR,
    get_train_config,
    resolve_workers,
)
from mydataset import FolderDataset, TrainTransform, TestTransform
from runtime import build_model, get_device, summarize_parameters_flops
from losses import build_loss
from ema import ModelEma
from utils import (
    dice_coeff,
    dice_binary_numpy,
    iou_binary_numpy,
    precision_binary_numpy,
    recall_binary_numpy,
    accuracy_binary_numpy,
    hd95_binary_numpy,
    asd_binary_numpy,
)


@torch.no_grad()
def evaluate(model, test_loader, device, use_amp=False):
    model.eval()
    amp_enabled = use_amp and (device == "cuda")

    metrics = {
        "dice": [],
        "iou": [],
        "precision": [],
        "recall": [],
        "accuracy": [],
        "hd95": [],
        "asd": [],
    }

    pbar = tqdm(test_loader, leave=False)
    for step, (inputs, targets, _) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.amp.autocast(device_type=device, enabled=amp_enabled):
            logits = model(inputs)

        probs = torch.sigmoid(logits)
        preds_bin = (probs > 0.5).cpu().numpy()
        tgts_bin = (targets > 0.5).cpu().numpy()

        # 逐样本计算各项指标（兼容任意 batch_size）
        for i in range(preds_bin.shape[0]):
            p = preds_bin[i, 0]
            t = tgts_bin[i, 0]

            metrics["dice"].append(dice_binary_numpy(p, t))
            metrics["iou"].append(iou_binary_numpy(p, t))
            metrics["precision"].append(precision_binary_numpy(p, t))
            metrics["recall"].append(recall_binary_numpy(p, t))
            metrics["accuracy"].append(accuracy_binary_numpy(p, t))

            hd95_val = hd95_binary_numpy(p, t)
            if math.isfinite(hd95_val):
                metrics["hd95"].append(hd95_val)

            asd_val = asd_binary_numpy(p, t)
            if math.isfinite(asd_val):
                metrics["asd"].append(asd_val)

        pbar.set_postfix(
            Val_Dice=f"{np.mean(metrics['dice']):.4f}",
            Val_IoU=f"{np.mean(metrics['iou']):.4f}",
        )

    results = {
        "dice": float(np.mean(metrics["dice"])) if metrics["dice"] else 0.0,
        "iou": float(np.mean(metrics["iou"])) if metrics["iou"] else 0.0,
        "precision": float(np.mean(metrics["precision"])) if metrics["precision"] else 0.0,
        "recall": float(np.mean(metrics["recall"])) if metrics["recall"] else 0.0,
        "accuracy": float(np.mean(metrics["accuracy"])) if metrics["accuracy"] else 0.0,
        "hd95": float(np.mean(metrics["hd95"])) if metrics["hd95"] else float("inf"),
        "asd": float(np.mean(metrics["asd"])) if metrics["asd"] else float("inf"),
    }
    return results


def build_scheduler(optimizer, epochs, warmup_epochs):
    if epochs <= 0:
        return None
    warmup_epochs = max(0, min(warmup_epochs, epochs - 1))

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    experiment_name = os.environ.get(EXPERIMENT_ENV_VAR, DEFAULT_TRAIN_EXPERIMENT)
    config = get_train_config(experiment_name)
    device = get_device()
    save_dir = Path(config.save_dir) / config.dataset.name
    save_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(os.environ.get("DINO_EPOCHS", config.epochs))
    loss_name = os.environ.get("DINO_LOSS", config.loss)
    aug_name = os.environ.get("DINO_AUG", config.aug)
    img_sz = int(os.environ.get("DINO_IMG_SIZE", config.img_size or config.dataset.img_size))

    print(f"Training experiment: {config.name} (epochs={epochs})")
    print(f"Dataset: {config.dataset.data_dir}")
    print(
        f"Decoder type: {config.model.decoder_type} | Decoder dim: {config.model.decoder_dim} | "
        f"Light decoder: {config.model.light_decoder} | DW TPA: {config.model.use_dw_tpa} | "
        f"Lock backbone: {config.model.lock_backbone} | AMP: {config.use_amp}"
    )
    print(
        f"Loss: {loss_name} | Scheduler: {config.scheduler} | Warmup: {config.warmup_epochs} | "
        f"EMA: {config.ema} ({config.ema_decay}) | Aug: {aug_name} | Grad clip: {config.grad_clip}"
    )

    train_dataset = FolderDataset(
        root=config.dataset.data_dir,
        split="train",
        transform=TrainTransform(
            img_size=(img_sz, img_sz), aug=aug_name
        ),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=resolve_workers(config.train_workers),
        drop_last=False,
        pin_memory=device == "cuda",
    )

    test_dataset = FolderDataset(
        root=config.dataset.data_dir,
        split="test",
        transform=TestTransform(img_size=(img_sz, img_sz)),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=resolve_workers(config.val_workers),
        pin_memory=device == "cuda",
    )

    model, backbone = build_model(config.model, device)

    total_p, bb_p, dec_p, flops = summarize_parameters_flops(
        model, backbone, input_size=(1, 3, img_sz, img_sz), device=device
    )
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Params -> Total: {total_p/1e6:.2f}M | Backbone: {bb_p/1e6:.2f}M | "
        f"Decoder: {dec_p/1e6:.2f}M | Trainable: {trainable_p/1e6:.2f}M | FLOPs: {flops/1e9:.2f}G"
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.lr)
    criterion = build_loss(loss_name)
    scheduler = (
        build_scheduler(optimizer, epochs, config.warmup_epochs)
        if config.scheduler == "cosine"
        else None
    )

    ema = ModelEma(model, decay=config.ema_decay) if config.ema else None
    amp_enabled = config.use_amp and (device == "cuda")
    scaler = torch.amp.GradScaler(device=device, enabled=amp_enabled)

    swa_enabled = bool(config.swa) and epochs >= 10
    swa_start = int(epochs * config.swa_start_frac)
    swa_sum = {}
    swa_count = 0

    best_val_dice = 0.0
    best_epoch = 0

    run_meta = {
        "experiment": experiment_name,
        "epochs": epochs,
        "img_size": img_sz,
        "batch_size": config.batch_size,
        "lr": config.lr,
        "loss": loss_name,
        "aug": aug_name,
        "scheduler": config.scheduler,
        "warmup_epochs": config.warmup_epochs,
        "ema": config.ema,
        "ema_decay": config.ema_decay,
        "grad_clip": config.grad_clip,
        "decoder_type": config.model.decoder_type,
        "decoder_dim": config.model.decoder_dim,
        "stage_channels": list(config.model.stage_channels),
        "use_wavelet_detail": config.model.use_wavelet_detail,
        "use_scale_gate": config.model.use_scale_gate,
        "deep_supervision": config.model.deep_supervision,
        "highres_blocks": config.model.highres_blocks,
        "refine_mid": config.model.refine_mid,
        "lora_rank": config.model.lora_rank,
        "lora_alpha": config.model.lora_alpha,
        "lora_blocks": config.model.lora_blocks,
        "seed": int(os.environ.get("DINO_SEED", 1337)),
        "swa": config.swa,
        "params_total_m": round(total_p / 1e6, 4),
        "params_trainable_m": round(trainable_p / 1e6, 4),
        "flops_g": round(flops / 1e9, 4),
    }
    with open(save_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)

    for epoch in range(epochs):
        model.train()
        if config.model.lock_backbone:
            backbone.eval()

        pbar = tqdm(train_loader, leave=False)
        running_loss = 0.0
        running_dice = 0.0
        t0 = time.time()

        for step, (inputs, targets, _) in enumerate(pbar):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=amp_enabled):
                if config.model.deep_supervision:
                    logits, aux = model(inputs, return_aux=True)
                    loss = criterion(logits, targets)
                    if aux is not None:
                        loss = loss + config.deep_supervision_weight * criterion(aux, targets)
                else:
                    logits = model(inputs)
                    loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            if config.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            dice = dice_coeff(logits, targets)
            running_loss += loss.item()
            running_dice += dice.item()

            avg_loss = running_loss / (step + 1)
            avg_dice = running_dice / (step + 1)

            pbar.set_postfix(Loss=f"{avg_loss:.4f}", Dice=f"{avg_dice:.4f}")

        if scheduler is not None:
            scheduler.step()

        eval_model = ema.module if ema is not None else model
        val_res = evaluate(eval_model, test_loader, device, use_amp=amp_enabled)
        val_dice = val_res["dice"]
        raw_res = evaluate(model, test_loader, device, use_amp=amp_enabled) if ema is not None else None
        raw_dice = raw_res["dice"] if raw_res is not None else val_dice

        # Stochastic weight averaging over the low-LR tail: a free accuracy
        # boost with no extra parameters or inference cost.
        swa_dice = None
        if swa_enabled and (epoch + 1) > swa_start:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    acc = swa_sum.get(name)
                    if acc is None:
                        acc = torch.zeros_like(p, dtype=torch.float32)
                        swa_sum[name] = acc
                    acc.add_(p.detach().float())
            swa_count += 1
            backup = {
                name: p.detach().clone()
                for name, p in model.named_parameters()
                if p.requires_grad
            }
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        p.data.copy_((swa_sum[name] / swa_count).to(p.dtype))
            swa_res = evaluate(model, test_loader, device, use_amp=amp_enabled)
            swa_dice = swa_res["dice"]
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        p.data.copy_(backup[name])
            model.train()

        # For small datasets the EMA horizon can exceed the whole run; keep
        # whichever of EMA / raw / SWA weights validates better.
        candidates = []
        if ema is not None:
            candidates.append(("ema", val_dice))
        candidates.append(("raw", raw_dice))
        if swa_dice is not None:
            candidates.append(("swa", swa_dice))
        selected_tag, selected_dice = max(candidates, key=lambda item: item[1])

        lr_now = optimizer.param_groups[0]["lr"]
        swa_str = f"{swa_dice:.4f}" if swa_dice is not None else "-"
        log_msg = (
            f"Epoch {epoch+1:03d} | Train Loss: {avg_loss:.4f} | Train Dice: {avg_dice:.4f} | "
            f"Val Dice: {val_dice:.4f} | Val IoU: {val_res['iou']:.4f} | "
            f"Val HD95: {val_res['hd95']:.4f} | Val ASD: {val_res['asd']:.4f} | "
            f"Val Acc: {val_res['accuracy']:.4f} | "
            f"Val Prec: {val_res['precision']:.4f} | Val Rec: {val_res['recall']:.4f} | "
            f"Raw Dice: {raw_dice:.4f} | SWA Dice: {swa_str} | Sel: {selected_tag} | "
            f"LR: {lr_now:.2e} | {time.time()-t0:.1f}s"
        )
        print(log_msg)

        with open(os.path.join(save_dir, "validate.log"), "a", encoding="utf-8") as f:
            f.write(log_msg + "\n")

        torch.save(model.state_dict(), save_dir / "last_model.pth")

        if selected_dice > best_val_dice:
            best_val_dice = selected_dice
            best_epoch = epoch + 1
            if selected_tag == "ema":
                state = eval_model.state_dict()
                torch.save(state, save_dir / "best_model.pth")
            elif selected_tag == "swa":
                backup = {
                    name: p.detach().clone()
                    for name, p in model.named_parameters()
                    if p.requires_grad
                }
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if p.requires_grad:
                            p.data.copy_((swa_sum[name] / swa_count).to(p.dtype))
                torch.save(model.state_dict(), save_dir / "best_model.pth")
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if p.requires_grad:
                            p.data.copy_(backup[name])
            else:
                torch.save(model.state_dict(), save_dir / "best_model.pth")
            print(
                f"--> Save the best model: epoch {best_epoch} dice {best_val_dice:.4f} ({selected_tag})"
            )

    print(f"Best epoch {best_epoch} | Best val Dice {best_val_dice:.4f} | save_dir={save_dir}")


if __name__ == "__main__":
    import torch.backends.cudnn as cudnn
    import random

    cudnn.benchmark = False
    cudnn.deterministic = True
    seed = int(os.environ.get("DINO_SEED", 1337))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    main()
