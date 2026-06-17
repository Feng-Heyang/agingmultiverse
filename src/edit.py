import os
import re
import time
from dataclasses import dataclass
import argparse
import torch
from einops import rearrange
from PIL import ExifTags, Image

from flux.sampling import denoise, get_schedule, prepare, unpack
from flux.util import (configs, embed_watermark, load_ae, load_clip,
                       load_flow_model, load_t5)
from transformers import pipeline
from PIL import Image
import numpy as np


import os
import math

from cloud.lifestyle import resolve_lifestyle_run, save_run_manifest
from gpu_memory import move_prepare_tensors, release_cuda, stash_prepare_tensors

NSFW_THRESHOLD = 0.85

@dataclass
class SamplingOptions:
    source_prompt: str
    target_prompt: str
    # prompt: str
    width: int
    height: int
    num_steps: int
    guidance: float
    seed: int | None

@torch.inference_mode()
def encode(init_image, torch_device, ae):
    init_image = torch.from_numpy(init_image).permute(2, 0, 1).float() / 127.5 - 1
    init_image = init_image.unsqueeze(0) 
    init_image = init_image.to(torch_device)
    init_image = ae.encode(init_image.to()).to(torch.bfloat16)
    return init_image

@torch.inference_mode()
def main(
    args,
    seed: int | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    num_steps: int | None = None,
    loop: bool = False,
    offload: bool = False,
    add_sampling_metadata: bool = True,
):
    """
    Sample the flux model. Either interactively (set `--loop`) or run for a
    single image.

    Args:
        name: Name of the model to load
        height: height of the sample in pixels (should be a multiple of 16)
        width: width of the sample in pixels (should be a multiple of 16)
        seed: Set a seed for sampling
        output_name: where to save the output image, `{idx}` will be replaced
            by the index of the sample
        prompt: Prompt used for sampling
        device: Pytorch device
        num_steps: number of sampling steps (default 4 for schnell, 50 for guidance distilled)
        loop: start an interactive session and sample multiple times
        guidance: guidance value used for guidance distillation
        add_sampling_metadata: Add the prompt to the image Exif metadata
    """
    torch.set_grad_enabled(False)
    name = args.name
    source_prompt = args.source_prompt
    target_prompt = args.target_prompt
    guidance = args.guidance
    output_dir = args.output_dir
    num_steps = args.num_steps
    offload = args.offload
    input_age = args.input_age
    target_age = args.target_age

    cloud_run = None
    if args.lifestyle:
        cloud_run = resolve_lifestyle_run(
            lifestyle_key=args.lifestyle,
            target_age=target_age,
            input_age=input_age,
            droplet_index=args.droplet_index,
            config_path=args.cloud_config,
            seed=args.seed if args.seed is not None else 42,
        )
        target_prompt = cloud_run["target_prompt"]
        args.inject = cloud_run["inject_step"]
        print(f"[Cloud] {cloud_run['label']} | Ex={cloud_run['cloud']['Ex']:.2f} "
              f"En={cloud_run['cloud']['En']:.2f} He={cloud_run['cloud']['He']:.2f}")
        print(f"[Cloud] edit_weight={cloud_run['edit_weight']:.3f} "
              f"guidance_strength={cloud_run['guidance_strength']:.3f} inject={cloud_run['inject_step']}")
        print(f"[Cloud] literature: {cloud_run['literature']}")

    nsfw_classifier = pipeline("image-classification", model="Falconsai/nsfw_image_detection", device=-1)

    if name not in configs:
        available = ", ".join(configs.keys())
        raise ValueError(f"Got unknown model name: {name}, chose from {available}")

    torch_device = torch.device(device)
    if num_steps is None:
        num_steps = 4 if name == "flux-schnell" else 25

    t5 = load_t5("cpu" if offload else torch_device, max_length=256 if name == "flux-schnell" else 512)
    clip = load_clip("cpu" if offload else torch_device)
    model = load_flow_model(name, device="cpu" if offload else torch_device)
    ae = load_ae(name, device="cpu" if offload else torch_device)

    if offload:
        model.cpu()
        torch.cuda.empty_cache()
        ae.encoder.to(torch_device)
    
    # New image loading and resizing logic
    init_image_pil = Image.open(args.source_img_dir).convert('RGB')
    image_size = getattr(args, "image_size", 1024)
    init_image_pil = init_image_pil.resize((image_size, image_size), Image.Resampling.LANCZOS)
    init_image = np.array(init_image_pil) # HWC numpy array

    # After resizing, init_image.shape is (fixed_size, fixed_size, 3)
    height = init_image.shape[0] # This will be fixed_size (1024)
    width = init_image.shape[1]  # This will be fixed_size (1024)

    # The init_image (HWC numpy array) is passed to encode
    init_image = encode(init_image, torch_device, ae)

    info = {}
    info['feature_path'] = args.feature_path
    info['feature'] = {}
    info['save_feature'] = args.save_feature
    info['inject_step'] = args.inject
    info['input_age'] = input_age
    info['direction_path'] = args.direction_path
    info['direction_cache'] = {}
    info['target_age'] = args.target_age
    info['age_low'] = 30
    info['age_high'] = 70
    info['feature_on_cpu'] = True
    if cloud_run:
        info['edit_weight'] = cloud_run['edit_weight']
        info['guidance_strength'] = cloud_run['guidance_strength']
    print(f"Target prompt: {target_prompt}")

    rng = torch.Generator(device="cpu")
    opts = SamplingOptions(
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        width=width,
        height=height,
        num_steps=num_steps,
        guidance=guidance,
        seed=seed,
    )

    if loop:
        opts = parse_prompt(opts)

    while opts is not None:
        if opts.seed is None:
            opts.seed = rng.seed()
        print(f"Generating with seed {opts.seed}:\n{opts.source_prompt}")
        t0 = time.perf_counter()

        opts.seed = None
        if offload:
            ae.encoder.cpu()
            release_cuda()
            t5, clip = t5.to(torch_device), clip.to(torch_device)

        
        if not os.path.exists(args.feature_path):
            os.mkdir(args.feature_path)

        inp = prepare(t5, clip, init_image, prompt=opts.source_prompt)
        stash_prepare_tensors(inp)
        inp_target = prepare(t5, clip, init_image, prompt=opts.target_prompt)
        stash_prepare_tensors(inp_target)
        timesteps = get_schedule(opts.num_steps, inp["img"].shape[1], shift=(name != "flux-schnell"))

        # offload TEs to CPU, load model to gpu
        if offload:
            t5, clip = t5.cpu(), clip.cpu()
            release_cuda()
            model = model.to(torch_device)

        move_prepare_tensors(inp, torch_device)
        # inversion initial noise
        z, info = denoise(model, **inp, timesteps=timesteps, guidance=1, inverse=True, info=info)
        stash_prepare_tensors(inp)
        
        inp_target["img"] = z
        move_prepare_tensors(inp_target, torch_device)

        timesteps = get_schedule(opts.num_steps, inp_target["img"].shape[1], shift=(name != "flux-schnell"))

        # denoise initial noise
        x, _ = denoise(model, **inp_target, timesteps=timesteps, guidance=guidance, inverse=False, info=info)
        info["feature"].clear()
        release_cuda()
        
        if offload:
            model.cpu()
            release_cuda()
            ae.decoder.to(x.device)

        # decode latents to pixel space
        batch_x = unpack(x.float(), opts.width, opts.height)

        for x in batch_x:
            x = x.unsqueeze(0)
            if cloud_run:
                out_name = (
                    f"{cloud_run['lifestyle_key']}_d{cloud_run['droplet_index']}_"
                    f"age{target_age}.jpg"
                )
            else:
                out_name = f"img_{target_age}.jpg"
            output_name = os.path.join(output_dir, out_name)
            
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            with torch.autocast(device_type=torch_device.type, dtype=torch.bfloat16):
                x = ae.decode(x)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            print(f"Done in {t1 - t0:.1f}s. Saving {output_name}")
            x = x.clamp(-1, 1)
            x = embed_watermark(x.float())
            x = rearrange(x[0], "c h w -> h w c")

            img = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())
            nsfw_score = [x["score"] for x in nsfw_classifier(img) if x["label"] == "nsfw"][0]
            
            if nsfw_score < NSFW_THRESHOLD:
                exif_data = Image.Exif()
                exif_data[ExifTags.Base.Software] = "AI generated;txt2img;flux"
                exif_data[ExifTags.Base.Make] = "Black Forest Labs"
                exif_data[ExifTags.Base.Model] = name
                if add_sampling_metadata:
                    exif_data[ExifTags.Base.ImageDescription] = source_prompt
                img.save(output_name)
                if cloud_run:
                    import json
                    cloud_run["output_image"] = output_name
                    manifest_path = os.path.join(output_dir, "manifest.json")
                    manifest = []
                    if os.path.exists(manifest_path):
                        with open(manifest_path, encoding="utf-8") as mf:
                            manifest = json.load(mf)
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
                print("Your generated image may contain NSFW content.")

            if loop:
                print("-" * 80)
                opts = parse_prompt(opts)
            else:
                opts = None


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default='flux-dev', type=str,
                        help='flux model')
    parser.add_argument('--source_img_dir', default='', type=str,
                        help='The path of the source image')
    parser.add_argument('--source_prompt', type=str,
                        help='describe the content of the source image (or leaves it as null)')
    parser.add_argument('--target_prompt', type=str, default=None,
                        help='describe the requirement of editing')
    parser.add_argument('--target_age', type=int, default=70,
                        help='target age of editing')
    parser.add_argument('--feature_path', type=str, default='feature',
                        help='the path to save the feature ')
    parser.add_argument('--guidance', type=float, default=5,
                        help='guidance scale')
    parser.add_argument('--num_steps', type=int, default=25,
                        help='the number of timesteps for inversion and denoising')
    parser.add_argument('--inject', type=int, default=20,
                        help='the number of timesteps which apply the feature sharing')
    parser.add_argument('--output_dir', default='output', type=str,
                        help='the path of the edited image')
    parser.add_argument('--offload', action='store_true', help='set it to True if the memory of GPU is not enough')
    parser.add_argument('--image_size', type=int, default=1024,
                        help='input/output square resolution (768 or 512 if VRAM is tight)')
    parser.add_argument('--input_age', type=int, default=30,
                        help='the input age of the source image')
    parser.add_argument('--direction_path', type=str, required=True,
                        help='the path to the directory containing precomputed aging direction features')
    parser.add_argument('--save_feature', action='store_true', default=False, 
                        help='Enable feature extraction and saving')
    parser.add_argument('--lifestyle', type=str, default=None,
                        help='Lifestyle key from config/lifestyle_factors.yaml')
    parser.add_argument('--cloud_config', type=str, default=None,
                        help='Path to lifestyle cloud YAML config')
    parser.add_argument('--droplet_index', type=int, default=0,
                        help='Cloud droplet index for multiverse branch sampling')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for cloud droplet sampling')

    args = parser.parse_args()
    if not args.lifestyle and not args.target_prompt:
        parser.error("--target_prompt is required when --lifestyle is not set")

    main(args)

