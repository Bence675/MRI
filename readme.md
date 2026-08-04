# MRI

## Download FOMO300K

The `download_fomo300k.py` script downloads the gated
[FOMO300K dataset](https://huggingface.co/datasets/FOMO-MRI/FOMO300K) while
preserving its directory structure. Before downloading, log in to Hugging Face
and accept the dataset access conditions.

```bash
python -m pip install --upgrade -r requirements.txt
huggingface-cli login
python download_fomo300k.py
```

The default destination is `/mnt/d/FOMO300K`. A different destination can be
provided as the first argument:

```bash
python download_fomo300k.py /path/to/FOMO300K
```

Alternatively, provide an access token through the `HF_TOKEN` environment
variable. The download can be rerun safely if it is interrupted.

The script downloads files directly to disk and limits parallel downloads to
four workers by default. Use `--max-workers` to adjust that limit.
