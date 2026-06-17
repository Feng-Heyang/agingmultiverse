"""Single-process batch inference: load FLUX once, loop target ages."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import torch

from batch_cloud_edit import _get_nsfw_classifier, _load_image, _save_image
from edit import SamplingOptions, encode
from gpu_memory import move_prepare_tensors, release_cuda, stash_prepare_tensors
from flux.sampling import denoise, get_schedule, prepare
from flux.util import configs, load_ae, load_clip, load_flow_model, load_t5


def target_prompt_for_age(age: int, gender: str = "male") -> str:
    if age <= 3:
        return (
            f"A photo of a {gender} toddler at {age} years old with a round soft face, "
            "smooth baby skin, large eyes, and chubby cheeks."
        )
    if age <= 12:
        return (
            f"A photo of a {gender} child at {age} years old with smooth skin, "
            "round cheeks, and youthful facial features."
        )
    if age <= 19:
        return (
            f"A photo of a {gender} teenager at {age} years old with clear skin "
            "and youthful facial features."
        )
    return (
        f"A photo of a {gender} at {age} years old with natural facial features "
        "and clear skin."
    )


@dataclass
class AgeBatchArgs:
    name: str
    source_img_dir: str
    source_prompt: str
    input_age: int
    target_ages: list[int]
    guidance: float
    num_steps: int
    inject: int
    output_dir: str
    direction_path: str
    feature_path: str
    offload: bool
    skip_existing: bool
    image_size: int
    gender: str


def run_age_batch(args: AgeBatchArgs) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(False)

    if args.name not in configs:
        available = ", ".join(configs.keys())
        raise ValueError(f"Unknown model name: {args.name}, choose from {available}")

    torch_device = torch.device(device)
    num_steps = args.num_steps or (4 if args.name == "flux-schnell" else 25)

    print(f"[AgeBatch] Loading models once on {device} ...", flush=True)
    t0_load = time.perf_counter()
    load_device = "cpu" if args.offload else torch_device
    t5 = load_t5(load_device, max_length=256 if args.name == "flux-schnell" else 512)
    clip = load_clip(load_device)
    model = load_flow_model(args.name, device="cpu" if args.offload else torch_device)
    ae = load_ae(args.name, device="cpu" if args.offload else torch_device)
    nsfw_classifier = None
    if args.offload:
        model.cpu()
        release_cuda()
    print(f"[AgeBatch] Models loaded in {time.perf_counter() - t0_load:.1f}s", flush=True)

    init_image, height, width = _load_image(args.source_img_dir, args.image_size)
    if args.offload:
        ae.encoder.to(torch_device)
    init_latent = encode(init_image, torch_device, ae)
    if args.offload:
        ae.encoder.cpu()
        release_cuda()

    os.makedirs(args.output_dir, exist_ok=True)
    if not os.path.exists(args.feature_path):
        os.mkdir(args.feature_path)

    manifest_path = os.path.join(args.output_dir, "manifest.json")
    manifest: list[dict] = []
    direction_cache: dict[str, torch.Tensor] = {}
    total_runs = len(args.target_ages)

    for run_idx, target_age in enumerate(args.target_ages, start=1):
        out_name = f"img_{target_age}.jpg"
        output_name = os.path.join(args.output_dir, out_name)

        if args.skip_existing and os.path.isfile(output_name) and os.path.getsize(output_name) > 10000:
            print(f"[{run_idx}/{total_runs}] skip existing age {target_age}")
            continue

        target_prompt = target_prompt_for_age(target_age, args.gender)
        print(f"\n[{run_idx}/{total_runs}] age {args.input_age} -> {target_age}")
        print(f"  prompt: {target_prompt}")

        info: dict = {
            "feature_path": args.feature_path,
            "feature": {},
            "save_feature": False,
            "inject_step": args.inject,
            "input_age": args.input_age,
            "direction_path": args.direction_path,
            "direction_cache": direction_cache,
            "target_age": target_age,
            "age_low": 30,
            "age_high": 70,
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
        z, info = denoise(model, **inp, timesteps=timesteps, guidance=1, inverse=True, info=info)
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
            manifest = [m for m in manifest if m.get("target_age") != target_age]
            manifest.append({
                "target_age": target_age,
                "input_age": args.input_age,
                "target_prompt": target_prompt,
                "output_image": output_name,
            })
            with open(manifest_path, "w", encoding="utf-8") as mf:
                json.dump(manifest, mf, indent=2, ensure_ascii=False)
        else:
            print(f"[{run_idx}/{total_runs}] Failed NSFW check for age {target_age}")

    print(f"\n[AgeBatch] Finished {len(manifest)} images in {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch age inference with one model load")
    parser.add_argument("--name", default="flux-dev", type=str)
    parser.add_argument("--source_img_dir", required=True, type=str)
    parser.add_argument("--source_prompt", required=True, type=str)
    parser.add_argument("--input_age", type=int, required=True)
    parser.add_argument("--target_ages", nargs="+", type=int, default=list(range(1, 21)))
    parser.add_argument("--gender", default="male", type=str)
    parser.add_argument("--guidance", type=float, default=2)
    parser.add_argument("--num_steps", type=int, default=15)
    parser.add_argument("--inject", type=int, default=3)
    parser.add_argument("--output_dir", default="output/ages", type=str)
    parser.add_argument("--direction_path", required=True, type=str)
    parser.add_argument("--feature_path", default="feature", type=str)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--no_skip_existing", action="store_true")
    ns = parser.parse_args()

    run_age_batch(AgeBatchArgs(
        name=ns.name,
        source_img_dir=ns.source_img_dir,
        source_prompt=ns.source_prompt,
        input_age=ns.input_age,
        target_ages=ns.target_ages,
        guidance=ns.guidance,
        num_steps=ns.num_steps,
        inject=ns.inject,
        output_dir=ns.output_dir,
        direction_path=ns.direction_path,
        feature_path=ns.feature_path,
        offload=ns.offload,
        skip_existing=not ns.no_skip_existing,
        image_size=ns.image_size,
        gender=ns.gender,
    ))


if __name__ == "__main__":
    main()
