#!/usr/bin/env python
"""Small-scale claim reproduction for CFG on-policy diffusion distillation.

The experiment keeps a public Stable Diffusion 1.5 backbone frozen, uses a
public IP-Adapter as a reference-conditioned teacher, and trains only UNet LoRA
weights in a text-only student. Every metric needed for the report is printed
to stdout because OpenResearch local-mode logs are the evidence channel.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from peft import LoraConfig
from PIL import Image


ROOT = Path(__file__).resolve().parent


def rank0() -> bool:
    return int(os.environ.get("LOCAL_RANK", "0")) == 0


def process_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def process_count() -> int:
    return int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1")))


def log(message: str, every_rank: bool = False) -> None:
    if rank0() or every_rank:
        print(f"REPLICA={process_rank()} {message}", flush=True)


def all_mean(value: torch.Tensor) -> torch.Tensor:
    return value.detach().float()


def wait_for_marker(path: Path, timeout_seconds: float = 1800.0) -> None:
    started = time.time()
    while not path.exists():
        if time.time() - started > timeout_seconds:
            raise TimeoutError(f"Timed out waiting for shared marker {path}")
        time.sleep(2.0)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def download_references(styles: list[dict[str, str]], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    # Separate concurrently launched pods slightly and retry boundedly. Wikimedia
    # may rate-limit simultaneous cold fetches from one cluster egress address.
    pod_hash = int(hashlib.sha256(os.uname().nodename.encode()).hexdigest()[:8], 16)
    time.sleep(float(pod_hash % 7))
    for style in styles:
        path = target / f"{style['id']}.jpg"
        if path.exists() and path.stat().st_size > 10_000:
            continue
        response = None
        for attempt in range(6):
            response = requests.get(
                style["url"],
                timeout=120,
                headers={
                    "User-Agent": (
                        "cfg-opd-reproduction/1.0 "
                        "(https://github.com/alphaXiv/"
                        "rethinking-classifier-free-guidance-in-on-policy)"
                    )
                },
            )
            if response.ok:
                break
            if response.status_code not in {429, 500, 502, 503, 504}:
                response.raise_for_status()
            time.sleep(5.0 * (attempt + 1))
        assert response is not None
        response.raise_for_status()
        path.write_bytes(response.content)
        with Image.open(path) as image:
            image.convert("RGB").resize((512, 512)).save(path, quality=92)


def text_embeddings(tokenizer: Any, text_encoder: Any, texts: list[str], device: torch.device) -> torch.Tensor:
    tokens = tokenizer(
        texts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        embeddings = text_encoder(tokens.input_ids.to(device), return_dict=False)[0]
    return embeddings


def student_predict(
    model: UNet2DConditionModel,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    embeds: torch.Tensor,
) -> torch.Tensor:
    return model(latents, timestep, encoder_hidden_states=embeds, return_dict=False)[0]


def teacher_predict(
    model: UNet2DConditionModel,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    embeds: torch.Tensor,
    image_embeds: list[torch.Tensor],
) -> torch.Tensor:
    return model(
        latents,
        timestep,
        encoder_hidden_states=embeds,
        added_cond_kwargs={"image_embeds": image_embeds},
        return_dict=False,
    )[0]


def guided(positive: torch.Tensor, negative: torch.Tensor, gamma: float) -> torch.Tensor:
    return gamma * positive + (1.0 - gamma) * negative


def normalized_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    numerator = F.mse_loss(prediction.float(), target.float())
    denominator = target.float().square().mean().clamp_min(1e-6)
    return numerator / denominator


def build_records(manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    heldout: list[dict[str, Any]] = []
    for style_index, style in enumerate(manifest["styles"]):
        for content in manifest["train_contents"]:
            train.append(
                {
                    "style_index": style_index,
                    "student_prompt": f"{content}, {style['id']}",
                    "teacher_prompt": f"{content}. Make the overall style consistent with the reference image.",
                    "content": content,
                }
            )
        for content in manifest["heldout_contents"]:
            heldout.append(
                {
                    "style_index": style_index,
                    "student_prompt": f"{content}, {style['id']}",
                    "teacher_prompt": f"{content}. Make the overall style consistent with the reference image.",
                    "content": content,
                }
            )
    return train, heldout


def prepare_models(config: dict[str, Any], device: torch.device, reference_images: list[Image.Image]):
    pipe = StableDiffusionPipeline.from_pretrained(
        config["model_id"],
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.load_ip_adapter(
        config["ip_adapter_id"],
        subfolder=config["ip_adapter_subfolder"],
        weight_name=config["ip_adapter_weight"],
    )
    pipe.set_ip_adapter_scale(config["ip_adapter_scale"])
    pipe.to(device)
    if pipe.image_encoder is not None:
        pipe.image_encoder.to(device=device, dtype=torch.float32)
        if hasattr(pipe.image_encoder, "set_attn_implementation"):
            pipe.image_encoder.set_attn_implementation("eager")

    teacher = pipe.unet
    teacher.eval()
    teacher.requires_grad_(False)
    teacher.enable_xformers_memory_efficient_attention() if False else None

    image_embeddings: list[list[torch.Tensor]] = []
    for image in reference_images:
        with torch.no_grad():
            embeds = pipe.prepare_ip_adapter_image_embeds(
                ip_adapter_image=image,
                ip_adapter_image_embeds=None,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
        image_embeddings.append([tensor.detach().to(dtype=torch.float16) for tensor in embeds])

    student = UNet2DConditionModel.from_pretrained(
        config["model_id"],
        subfolder="unet",
        torch_dtype=torch.float16,
    )
    student.requires_grad_(False)
    student.add_adapter(
        LoraConfig(
            r=config["lora_rank"],
            lora_alpha=2 * config["lora_rank"],
            init_lora_weights=True,
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    student.enable_gradient_checkpointing()
    student.to(device)
    for parameter in student.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    student.train()

    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    scheduler.set_timesteps(config["inference_steps"], device=device)
    return pipe, teacher, student, scheduler, image_embeddings


def collect_embeds(
    pipe: StableDiffusionPipeline,
    train_records: list[dict[str, Any]],
    heldout_records: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    all_records = train_records + heldout_records
    student_prompts = [record["student_prompt"] for record in all_records]
    teacher_prompts = [record["teacher_prompt"] for record in all_records]
    student = text_embeddings(pipe.tokenizer, pipe.text_encoder, student_prompts, device)
    teacher = text_embeddings(pipe.tokenizer, pipe.text_encoder, teacher_prompts, device)
    null = text_embeddings(pipe.tokenizer, pipe.text_encoder, [""], device)
    return {"student": student, "teacher": teacher, "null": null}


@torch.no_grad()
def rollout_to_depth(
    student: UNet2DConditionModel,
    scheduler: DDIMScheduler,
    latents: torch.Tensor,
    positive_embed: torch.Tensor,
    negative_embed: torch.Tensor,
    depth: int,
    gamma: float,
) -> torch.Tensor:
    state = latents
    for index in range(depth):
        timestep = scheduler.timesteps[index]
        positive = student_predict(student, state, timestep, positive_embed)
        negative = student_predict(student, state, timestep, negative_embed)
        state = scheduler.step(guided(positive, negative, gamma), timestep, state, eta=0.0).prev_sample
    return state.detach()


def train(
    config: dict[str, Any],
    teacher: UNet2DConditionModel,
    student: UNet2DConditionModel,
    scheduler: DDIMScheduler,
    image_embeddings: list[list[torch.Tensor]],
    embeds: dict[str, torch.Tensor],
    train_records: list[dict[str, Any]],
    device: torch.device,
) -> tuple[list[dict[str, float]], float]:
    objective = config["objective"]
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    world = process_count()
    rank = process_rank()
    history: list[dict[str, float]] = []
    started = time.time()

    log(
        "CONFIG_JSON="
        + json.dumps(
            {
                **config,
                "world_size": world,
                "replica": rank,
                "replica_seed": config["seed"] + rank,
                "gpu_name": torch.cuda.get_device_name(device),
                "train_records": len(train_records),
                "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            },
            sort_keys=True,
        ),
        every_rank=True,
    )

    for step in range(config["steps"]):
        optimizer.zero_grad(set_to_none=True)
        record_index = (step * world + rank) % len(train_records)
        record = train_records[record_index]
        style_index = record["style_index"]
        generator = torch.Generator(device=device).manual_seed(
            config["seed"] * 1_000_003 + step * world + rank
        )
        latent_shape = (1, student.config.in_channels, config["resolution"] // 8, config["resolution"] // 8)
        initial = torch.randn(latent_shape, generator=generator, device=device, dtype=torch.float16)
        initial = initial * scheduler.init_noise_sigma
        depth = step % (config["max_rollout_depth"] + 1)
        positive_embed_s = embeds["student"][record_index : record_index + 1]
        positive_embed_t = embeds["teacher"][record_index : record_index + 1]
        negative_embed = embeds["null"]
        state = rollout_to_depth(
            student,
            scheduler,
            initial,
            positive_embed_s,
            negative_embed,
            depth,
            config["train_guidance"],
        )
        timestep = scheduler.timesteps[depth]

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            teacher_positive = teacher_predict(
                teacher, state, timestep, positive_embed_t, image_embeddings[style_index]
            )
            teacher_negative = teacher_predict(
                teacher, state, timestep, negative_embed, image_embeddings[style_index]
            )

        with torch.autocast("cuda", dtype=torch.float16):
            student_positive = student_predict(student, state, timestep, positive_embed_s)
            student_negative = student_predict(student, state, timestep, negative_embed)
            if objective == "naive":
                loss = F.mse_loss(
                    guided(student_positive, student_negative, config["train_guidance"]),
                    guided(teacher_positive, teacher_negative, config["train_guidance"]),
                )
            elif objective == "pdm":
                positive_loss = F.mse_loss(student_positive, teacher_positive)
                direction_loss = F.mse_loss(
                    student_positive - student_negative,
                    teacher_positive - teacher_negative,
                )
                loss = positive_loss + config["pdm_lambda"] * direction_loss
            elif objective == "ibm":
                positive_loss = F.mse_loss(student_positive, teacher_positive)
                negative_loss = F.mse_loss(student_negative, teacher_negative)
                loss = (
                    config["train_guidance"] ** 2 * positive_loss
                    + (config["train_guidance"] - 1.0) ** 2 * negative_loss
                )
            elif objective == "positive":
                loss = F.mse_loss(student_positive, teacher_positive)
            else:
                raise ValueError(f"Unknown objective: {objective}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()

        metrics_tensor = torch.stack(
            [
                loss.detach().float(),
                normalized_mse(student_positive, teacher_positive),
                normalized_mse(student_negative, teacher_negative),
                normalized_mse(
                    guided(student_positive, student_negative, config["train_guidance"]),
                    guided(teacher_positive, teacher_negative, config["train_guidance"]),
                ),
            ]
        )
        metrics_tensor = all_mean(metrics_tensor)
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == config["steps"]:
            row = {
                "step": step + 1,
                "loss": metrics_tensor[0].item(),
                "positive_nmse": metrics_tensor[1].item(),
                "negative_nmse": metrics_tensor[2].item(),
                "guided_nmse": metrics_tensor[3].item(),
                "elapsed_seconds": time.time() - started,
            }
            history.append(row)
            log("TRAIN_METRIC=" + json.dumps(row, sort_keys=True), every_rank=True)

    return history, time.time() - started


@torch.no_grad()
def evaluate(
    config: dict[str, Any],
    teacher: UNet2DConditionModel,
    student: UNet2DConditionModel,
    scheduler: DDIMScheduler,
    image_embeddings: list[list[torch.Tensor]],
    embeds: dict[str, torch.Tensor],
    train_count: int,
    heldout_records: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, float]]:
    student.eval()
    rows: list[dict[str, float]] = []
    num_conditions = len(heldout_records) * config["eval_repeats"]

    for gamma in config["eval_guidance"]:
        accum = torch.zeros(8, device=device, dtype=torch.float64)
        for flat_index in range(num_conditions):
            repeat = flat_index // len(heldout_records)
            local_index = flat_index % len(heldout_records)
            record = heldout_records[local_index]
            embed_index = train_count + local_index
            generator = torch.Generator(device=device).manual_seed(
                config["seed"] * 9_999_991 + repeat * len(heldout_records) + local_index
            )
            shape = (1, student.config.in_channels, config["resolution"] // 8, config["resolution"] // 8)
            initial = torch.randn(shape, generator=generator, device=device, dtype=torch.float16)
            initial = initial * scheduler.init_noise_sigma
            depth = min(config["max_rollout_depth"], len(scheduler.timesteps) - 1)
            state = rollout_to_depth(
                student,
                scheduler,
                initial,
                embeds["student"][embed_index : embed_index + 1],
                embeds["null"],
                depth,
                gamma,
            )
            timestep = scheduler.timesteps[depth]
            style_index = record["style_index"]
            with torch.autocast("cuda", dtype=torch.float16):
                sp = student_predict(
                    student, state, timestep, embeds["student"][embed_index : embed_index + 1]
                )
                sn = student_predict(student, state, timestep, embeds["null"])
                tp = teacher_predict(
                    teacher,
                    state,
                    timestep,
                    embeds["teacher"][embed_index : embed_index + 1],
                    image_embeddings[style_index],
                )
                tn = teacher_predict(
                    teacher, state, timestep, embeds["null"], image_embeddings[style_index]
                )
            positive = normalized_mse(sp, tp)
            negative = normalized_mse(sn, tn)
            direction = normalized_mse(sp - sn, tp - tn)
            guided_error = normalized_mse(guided(sp, sn, gamma), guided(tp, tn, gamma))
            train_guided_error = normalized_mse(
                guided(sp, sn, config["train_guidance"]),
                guided(tp, tn, config["train_guidance"]),
            )
            compensation_cosine = F.cosine_similarity(
                (tp - sp).flatten().float(),
                (tn - sn).flatten().float(),
                dim=0,
            )
            accum += torch.tensor(
                [
                    positive.item(),
                    negative.item(),
                    direction.item(),
                    guided_error.item(),
                    train_guided_error.item(),
                    compensation_cosine.item(),
                    1.0,
                    float(flat_index),
                ],
                device=device,
                dtype=torch.float64,
            )
        count = max(accum[6].item(), 1.0)
        row = {
            "guidance": float(gamma),
            "positive_nmse": accum[0].item() / count,
            "negative_nmse": accum[1].item() / count,
            "direction_nmse": accum[2].item() / count,
            "guided_nmse": accum[3].item() / count,
            "guided_nmse_at_train_scale": accum[4].item() / count,
            "branch_error_cosine": accum[5].item() / count,
            "samples": int(count),
        }
        rows.append(row)
        log("EVAL_METRIC=" + json.dumps(row, sort_keys=True), every_rank=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    seed_everything(config["seed"] + process_rank())
    total_started = time.time()

    manifest = json.loads((ROOT / "data/styles.json").read_text())
    train_records, heldout_records = build_records(manifest)
    references_dir = Path(os.environ.get("HF_HOME", "/cache/huggingface")) / "cfg-opd-references"
    references_ready = references_dir / ".ready"
    if rank0():
        download_references(manifest["styles"], references_dir)
        references_ready.touch()
    else:
        wait_for_marker(references_ready)
    reference_images = [
        Image.open(references_dir / f"{style['id']}.jpg").convert("RGB") for style in manifest["styles"]
    ]

    # Rank zero warms the pod-local cache; the remaining ranks load only after all
    # public checkpoints are present, avoiding eight concurrent remote downloads.
    models_ready = Path(os.environ.get("HF_HOME", "/cache/huggingface")) / ".models-ready"
    if rank0():
        warm = StableDiffusionPipeline.from_pretrained(
            config["model_id"],
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
        )
        warm.load_ip_adapter(
            config["ip_adapter_id"],
            subfolder=config["ip_adapter_subfolder"],
            weight_name=config["ip_adapter_weight"],
        )
        del warm
        models_ready.touch()
    else:
        wait_for_marker(models_ready)

    pipe, teacher, student, scheduler, image_embeddings = prepare_models(
        config, device, reference_images
    )
    embeds = collect_embeds(pipe, train_records, heldout_records, device)
    pipe.text_encoder.to("cpu")
    if pipe.image_encoder is not None:
        pipe.image_encoder.to("cpu")
    torch.cuda.empty_cache()

    history, train_seconds = train(
        config,
        teacher,
        student,
        scheduler,
        image_embeddings,
        embeds,
        train_records,
        device,
    )
    eval_rows = evaluate(
        config,
        teacher,
        student,
        scheduler,
        image_embeddings,
        embeds,
        len(train_records),
        heldout_records,
        device,
    )
    total_seconds = time.time() - total_started
    initial = history[0]
    final = history[-1]
    summary = {
        "objective": config["objective"],
        "seed": config["seed"] + process_rank(),
        "replica": process_rank(),
        "model": config["model_id"],
        "teacher_adapter": config["ip_adapter_id"],
        "public_reference_set": "6 public-domain/CC0 Wikimedia Commons artworks",
        "train_records": len(train_records),
        "heldout_prompts": len(heldout_records),
        "eval_repeats": config["eval_repeats"],
        "train_steps": config["steps"],
        "gpu_model": torch.cuda.get_device_name(device),
        "gpu_count": process_count(),
        "train_wall_seconds": train_seconds,
        "total_wall_seconds": total_seconds,
        "initial_positive_nmse": initial["positive_nmse"],
        "final_positive_nmse": final["positive_nmse"],
        "positive_change_pct": 100.0
        * (final["positive_nmse"] - initial["positive_nmse"])
        / max(initial["positive_nmse"], 1e-12),
        "initial_negative_nmse": initial["negative_nmse"],
        "final_negative_nmse": final["negative_nmse"],
        "negative_change_pct": 100.0
        * (final["negative_nmse"] - initial["negative_nmse"])
        / max(initial["negative_nmse"], 1e-12),
        "training_history": history,
        "evaluation": eval_rows,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    print(
        f"REPLICA={process_rank()} FINAL_METRICS_JSON="
        + json.dumps(summary, sort_keys=True),
        flush=True,
    )


if __name__ == "__main__":
    main()
