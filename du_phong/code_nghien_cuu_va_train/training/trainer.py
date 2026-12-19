from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from thiho.config import Config
from thiho.model.checkpoint import save_checkpoint
from thiho.model.network import CosFaceHead, WriterNet, bw_batch_to_tensor
from thiho.model.registry import MODEL_REGISTRY
from thiho.training.sampler import WriterBatchSampler


def assert_cuda_available() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Không tìm thấy GPU CUDA! Lệnh train bắt buộc phải có GPU CUDA (không dạy trên CPU)."
        )
    return torch.device("cuda")


def train_model(
    model_name: str,
    pages: list[tuple[str, object]],
    out_pth: Path | str,
    manifest_meta: dict[str, Any],
    cfg: Config,
    steps_override: int | None = None,
) -> dict[int, float]:
    device = assert_cuda_available()
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg.training.seed)
    torch.cuda.manual_seed_all(cfg.training.seed)

    spec = MODEL_REGISTRY[model_name]
    sampler = WriterBatchSampler(pages, cfg)  # type: ignore[arg-type]

    # Khởi tạo đúng thứ tự Mục 8.15: thân timm -> proj -> ma trận lớp W
    net = WriterNet(
        backbone=spec.backbone,
        emb_dim=cfg.features.emb_dim,
        pretrained=True,
        token_layer=spec.token_layer,
    )
    head = CosFaceHead(
        num_classes=sampler.num_writers,
        emb_dim=cfg.features.emb_dim,
        s=cfg.training.cosface_s,
        m=cfg.training.cosface_m,
    )
    net.to(device)
    head.to(device)
    net.train()
    head.train()

    total_steps = steps_override if steps_override is not None else cfg.training.steps
    opt = torch.optim.AdamW(
        [
            {"params": net.body.parameters(), "lr": cfg.training.lr_body},
            {
                "params": [*net.proj.parameters(), *head.parameters()],
                "lr": cfg.training.lr_head,
            },
        ],
        weight_decay=cfg.training.weight_decay,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[cfg.training.lr_body, cfg.training.lr_head],
        total_steps=total_steps,
        pct_start=cfg.training.pct_start,
    )
    scaler = torch.amp.GradScaler("cuda")

    run_loss = 0.0
    logged_losses: dict[int, float] = {}
    log_set = set(cfg.training.log_steps) | {total_steps - 1}

    for step in range(total_steps):
        batch_bw, batch_y = sampler.next_batch()
        x = bw_batch_to_tensor(batch_bw, cfg.features.imagenet_mean, cfg.features.imagenet_std, device)
        targets = torch.from_numpy(batch_y).to(device=device, dtype=torch.long)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            emb = net.embed(x)
            loss = head(emb, targets)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

        loss_val = float(loss.detach().item())
        run_loss = loss_val if step == 0 else (cfg.training.ema_decay * run_loss + (1.0 - cfg.training.ema_decay) * loss_val)
        if step in log_set:
            logged_losses[step] = round(run_loss, 3)
            print(f"[{manifest_meta.get('ten', model_name)}] bước {step:4d}/{total_steps}: loss={run_loss:.3f}", flush=True)

    full_manifest = {
        "ten": manifest_meta.get("ten", Path(out_pth).stem),
        "mo_hinh": model_name,
        "backbone": spec.backbone,
        "tang_token": spec.token_layer,
        "emb_dim": cfg.features.emb_dim,
        "du_lieu": manifest_meta["du_lieu"],
        "cong_thuc": {
            "steps": total_steps,
            "batch": cfg.training.batch_size,
            "cosface_s": cfg.training.cosface_s,
            "cosface_m": cfg.training.cosface_m,
            "seed": cfg.training.seed,
        },
        "loss_cuoi": round(run_loss, 3),
        "loss_theo_buoc": {str(k): v for k, v in sorted(logged_losses.items())},
        "nguon": manifest_meta.get("nguon", "dạy lại theo đặc tả"),
    }
    save_checkpoint(net, out_pth, full_manifest)
    return logged_losses
