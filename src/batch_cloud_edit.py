"""Single-process batch cloud inference: load FLUX once, loop lifestyles × droplets."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from einops import rearrange
from PIL import ExifTags, Image
from transformers import pipeline

from cloud.lifestyle import resolve_lifestyle_run, save_run_manifest
from edit import NSFW_THRESHOLD, SamplingOptions, encode
from gpu_memory import move_prepare_tensors, release_cuda, stash_prepare_tensors
from flux.sampling import denoise, get_schedule, prepare, unpack
from flux.util import configs, embed_watermark, load_ae, load_clip, load_flow_model, load_t5


@dataclass
class BatchArgs:
    name: str
    source_img_dir: str
    source_prompt: str
    target_age: int
    input_age: int
    guidance: float
    num_steps: int
    inject: int
    output_dir: str
    direction_path: str
    feature_path: str
    cloud_config: str | None
    lifestyles: list[str]
    droplets: list[int]
    seed_base: int
    offload: bool
    skip_existing: bool
    image_size: int


def _load_image(path: str, size: int = 1024) -> tuple[np.ndarray, int, int]:
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.array(img)
    return arr, arr.shape[0], arr.shape[1]


def _get_nsfw_classifier(existing):
    if existing is not None:
        return existing
    print("[Batch] Loading NSFW classifier (CPU) ...", flush=True)
    return pipeline(
        "image-classification",
        model="Falconsai/nsfw_image_detection",
        device=-1,
    )


def _save_image(
    ae,
    x,
    width: int,
    height: int,
    torch_device: torch.device,
    output_name: str,
    nsfw_classifier,
    name: str,
    source_prompt: str,
) -> bool:
    batch_x = unpack(x.float(), width, height)
    saved = False
    for sample in batch_x:
        sample = sample.unsqueeze(0)
        with torch.autocast(device_type=torch_device.type, dtype=torch.bfloat16):
            sample = ae.decode(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sample = sample.clamp(-1, 1)
        sample = embed_watermark(sample.float())
        sample = rearrange(sample[0], "c h w -> h w c")
        img = Image.fromarray((127.5 * (sample + 1.0)).cpu().byte().numpy())
        nsfw_score = [item["score"] for item in nsfw_classifier(img) if item["label"] == "nsfw"][0]
        if nsfw_score >= NSFW_THRESHOLD:
            print("Your generated image may contain NSFW content.")
            continue
        exif_data = Image.Exif()
        exif_data[ExifTags.Base.Software] = "AI generated;txt2img;flux"
        exif_data[ExifTags.Base.Make] = "Black Forest Labs"
        exif_data[ExifTags.Base.Model] = name
        exif_data[ExifTags.Base.ImageDescription] = source_prompt
        img.save(output_name)
        saved = True
    return saved


def run_batch(args: BatchArgs) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(False)

    if args.name not in configs:
        available = ", ".join(configs.keys())
        raise ValueError(f"Unknown model name: {args.name}, choose from {available}")

    torch_device = torch.device(device)
    num_steps = args.num_steps or (4 if args.name == "flux-schnell" else 25)

    print(f"[Batch] Loading models once on {device} ...", flush=True)
    t0_load = time.perf_counter()
    # Load text encoders on CPU first to avoid GPU driver hangs during weight copy.
    load_device = "cpu" if args.offload else torch_device
    print(f"[Batch] Loading T5 on {load_device} ...", flush=True)
    t_t5 = time.perf_counter()
    t5 = load_t5(load_device, max_length=256 if args.name == "flux-schnell" else 512)
    print(f"[Batch] T5 loaded in {time.perf_counter() - t_t5:.1f}s", flush=True)
    print(f"[Batch] Loading CLIP on {load_device} ...", flush=True)
    t_clip = time.perf_counter()
    clip = load_clip(load_device)
    print(f"[Batch] CLIP loaded in {time.perf_counter() - t_clip:.1f}s", flush=True)
    print("[Batch] Loading FLUX + AE ...", flush=True)
    t_flux = time.perf_counter()
    model = load_flow_model(args.name, device="cpu" if args.offload else torch_device)
    print(f"[Batch] FLUX loaded in {time.perf_counter() - t_flux:.1f}s", flush=True)
    t_ae = time.perf_counter()
    ae = load_ae(args.name, device="cpu" if args.offload else torch_device)
    print(f"[Batch] AE loaded in {time.perf_counter() - t_ae:.1f}s", flush=True)
    nsfw_classifier = None
    if args.offload:
        model.cpu()
        release_cuda()
    print(f"[Batch] Models loaded in {time.perf_counter() - t0_load:.1f}s", flush=True)

    init_image, height, width = _load_image(args.source_img_dir, args.image_size)
    if args.offload:
        print("[Batch] Moving AE encoder to GPU for image encode ...", flush=True)
        ae.encoder.to(torch_device)
    init_latent = encode(init_image, torch_device, ae)
    if args.offload:
        ae.encoder.cpu()
        release_cuda()
        print("[Batch] Image encoded to latent", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    if not os.path.exists(args.feature_path):
        os.mkdir(args.feature_path)

    manifest_path = os.path.join(args.output_dir, "manifest.json")
    manifest: list[dict] = []
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as mf:
            manifest = json.load(mf)

    direction_cache: dict[str, torch.Tensor] = {}
    total_runs = len(args.lifestyles) * len(args.droplets)
    run_idx = 0

    for lifestyle in args.lifestyles:
        for droplet in args.droplets:
            run_idx += 1
            out_name = f"{lifestyle}_d{droplet}_age{args.target_age}.jpg"
            output_name = os.path.join(args.output_dir, out_name)

            if args.skip_existing and os.path.isfile(output_name) and os.path.getsize(output_name) > 10000:
                print(f"[{run_idx}/{total_runs}] skip existing {out_name}")
                continue

            cloud_run = resolve_lifestyle_run(
                lifestyle_key=lifestyle,
                target_age=args.target_age,
                input_age=args.input_age,
                droplet_index=droplet,
                config_path=args.cloud_config,
                seed=args.seed_base + droplet,
            )
            target_prompt = cloud_run["target_prompt"]
            inject_step = cloud_run["inject_step"]

            print(
                f"\n[{run_idx}/{total_runs}] {cloud_run['label']} | "
                f"Ex={cloud_run['cloud']['Ex']:.2f} edit_weight={cloud_run['edit_weight']:.3f} "
                f"inject={inject_step}"
            )

            info: dict = {
                "feature_path": args.feature_path,
                "feature": {},
                "save_feature": False,
                "inject_step": inject_step,
                "input_age": args.input_age,
                "direction_path": args.direction_path,
                "direction_cache": direction_cache,
                "target_age": args.target_age,
                "age_low": 30,
                "age_high": 70,
                "edit_weight": cloud_run["edit_weight"],
                "guidance_strength": cloud_run["guidance_strength"],
                "feature_on_cpu": True,
            }

            opts = SamplingOptions(
                source_prompt=args.source_prompt,
                target_prompt=target_prompt,
                width=width,
                height=height,
                num_steps=num_steps,
                guidance=args.guidance,
                seed=None,
            )

            t0 = time.perf_counter()
            if args.offload:
                release_cuda()
                t5, clip = t5.to(torch_device), clip.to(torch_device)

            inp = prepare(t5, clip, init_latent, prompt=opts.source_prompt)
            stash_prepare_tensors(inp)
            inp_target = prepare(t5, clip, init_latent, prompt=opts.target_prompt)
            stash_prepare_tensors(inp_target)
            timesteps = get_schedule(opts.num_steps, inp["img"].shape[1], shift=(args.name != "flux-schnell"))

            if args.offload:
                t5, clip = t5.cpu(), clip.cpu()
                release_cuda()
                model = model.to(torch_device)

            move_prepare_tensors(inp, torch_device)
            z, info = denoise(
                model, **inp, timesteps=timesteps, guidance=1, inverse=True, info=info
            )
            stash_prepare_tensors(inp)
            inp_target["img"] = z
            move_prepare_tensors(inp_target, torch_device)
            timesteps = get_schedule(
                opts.num_steps, inp_target["img"].shape[1], shift=(args.name != "flux-schnell")
            )
            x, _ = denoise(
                model,
                **inp_target,
                timesteps=timesteps,
                guidance=opts.guidance,
                inverse=False,
                info=info,
            )
            info["feature"].clear()
            direction_cache.clear()
            release_cuda()

            if args.offload:
                model.cpu()
                release_cuda()
                ae.decoder.to(x.device)

            if nsfw_classifier is None:
                nsfw_classifier = _get_nsfw_classifier(None)
            saved = _save_image(
                ae, x, width, height, torch_device, output_name,
                nsfw_classifier, args.name, args.source_prompt,
            )
            elapsed = time.perf_counter() - t0
            if saved:
                print(f"[{run_idx}/{total_runs}] Done in {elapsed:.1f}s -> {output_name}")
                cloud_run["output_image"] = output_name
                manifest = [
                    m for m in manifest
                    if not (
                        m.get("lifestyle_key") == cloud_run["lifestyle_key"]
                        and m.get("droplet_index") == cloud_run["droplet_index"]
                    )
                ]
                manifest.append(cloud_run)
                save_run_manifest(manifest, manifest_path)
            else:
                print(f"[{run_idx}/{total_runs}] Failed NSFW check for {output_name}")

    print(f"\n[Batch] Finished. direction cache size: {len(direction_cache)} tensors")
    print(f"[Batch] Manifest: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-process batch cloud inference")
    parser.add_argument("--name", default="flux-dev", type=str)
    parser.add_argument("--source_img_dir", required=True, type=str)
    parser.add_argument("--source_prompt", required=True, type=str)
    parser.add_argument("--target_age", type=int, default=60)
    parser.add_argument("--input_age", type=int, default=23)
    parser.add_argument("--guidance", type=float, default=2)
    parser.add_argument("--num_steps", type=int, default=15)
    parser.add_argument("--inject", type=int, default=3, help="fallback if lifestyle unset")
    parser.add_argument("--output_dir", default="output/cloud", type=str)
    parser.add_argument("--direction_path", required=True, type=str)
    parser.add_argument("--feature_path", default="feature", type=str)
    parser.add_argument("--cloud_config", type=str, default=None)
    parser.add_argument(
        "--lifestyles",
        nargs="+",
        default=["baseline_healthy", "exercise_regular", "smoking_heavy", "sun_exposure"],
    )
    parser.add_argument("--droplets", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--seed_base", type=int, default=42)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--image_size", type=int, default=1024,
                        help="square resolution; try 768 or 512 if VRAM is tight")
    parser.add_argument("--no_skip_existing", action="store_true")

    ns = parser.parse_args()
    batch_args = BatchArgs(
        name=ns.name,
        source_img_dir=ns.source_img_dir,
        source_prompt=ns.source_prompt,
        target_age=ns.target_age,
        input_age=ns.input_age,
        guidance=ns.guidance,
        num_steps=ns.num_steps,
        inject=ns.inject,
        output_dir=ns.output_dir,
        direction_path=ns.direction_path,
        feature_path=ns.feature_path,
        cloud_config=ns.cloud_config,
        lifestyles=ns.lifestyles,
        droplets=ns.droplets,
        seed_base=ns.seed_base,
        offload=ns.offload,
        skip_existing=not ns.no_skip_existing,
        image_size=ns.image_size,
    )
    run_batch(batch_args)


if __name__ == "__main__":
    main()
