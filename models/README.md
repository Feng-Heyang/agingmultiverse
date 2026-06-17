# Model weights (not in git)

Place downloaded weights here. Large files are excluded from version control.

## FLUX.1-dev

Download from [HuggingFace FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) (accept license first):

```bash
mkdir -p FLUX.1-dev
# flux1-dev.safetensors (~23GB) and ae.safetensors into FLUX.1-dev/
```

Or set `FLUX_DEV` / `AE` env vars to your local paths; the code falls back to HuggingFace Hub download when unset.

## T5 encoder (optional, speeds up loading)

```bash
bash download_t5.sh
```

Downloads `city96/t5-v1_1-xxl-encoder-bf16` into `t5-v1_1-xxl-encoder-bf16/`.

## Aging direction (.pth)

Precomputed directions are **not** in git (~90GB). Download with:

```bash
bash direction/download_pth.sh
```

See also: https://agingmultiverse.cs.unc.edu/download/
