# MRI

## Generic preprocessing

Use the generic wrapper to run the same preprocessing flow as PT001/PT020 for another dataset:

```bash
python generic_preprocess_dataset.py \
  --dataset-id PT020_HCP_Wu_Minn \
  --source-dir /mnt/d/FOMO300K/PT020_HCP_Wu_Minn \
  --subdir sub-0001 \
  --task-name PT020_HCP_Wu_Minn \
  --processes 4 \
  --save-as-tensor
```

The script will look for a matching preprocessing module under the bundled asparagus_preprocessing package and invoke its main entrypoint with the supplied arguments.

## Latent diffusion workflow

Stage 1 streams the full FOMO300K source tree from the D disk, stages only the next 5 top-level PT datasets into a temporary `.pt` cache, trains on CUDA, and deletes the staged batch before moving on:

```bash
python train_latent_autoencoder.py /mnt/d/FOMO300K \
  --tmp-dir /mnt/d/fomo_tmp_latents \
  --datasets-per-batch 5 \
  --target-shape 48 128 128 \
  --batch-size 2 \
  --device cuda \
  --epochs 50
```

Stage 2 freezes that autoencoder and trains a MONAI latent diffusion UNet in latent space against the true injected noise, using the same streamed temp-cache workflow:

```bash
python train_latent_diffusion.py /mnt/d/FOMO300K \
  checkpoints/autoencoder/best_autoencoder.pt \
  --tmp-dir /mnt/d/fomo_tmp_latents \
  --datasets-per-batch 5 \
  --target-shape 48 128 128 \
  --batch-size 2 \
  --device cuda \
  --epochs 100
```

Stage 3 reconstructs a volume, saves the reconstruction, and writes an absolute difference map for anomaly-style inspection:

```bash
python infer_latent_diffusion.py \
  /mnt/d/fomo_tmp_latents/PT020_HCP_Wu_Minn/example.pt \
  checkpoints/autoencoder/best_autoencoder.pt \
  checkpoints/diffusion/best_diffusion.pt \
  --target-shape 48 128 128 \
  --device cuda \
  --output-dir outputs/latent_diffusion
```

The implementation lives under `latent_diffusion/` and now uses MONAI `AutoencoderKL` and `DiffusionModelUNet` when MONAI is installed, with a fallback implementation kept for portability.
