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
