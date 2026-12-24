FLA-DINO: Frequency-Guided Lightweight Adaptation of DINOv3 for Gastric Histopathological Image Segmentation




## DINOv3 repository
Clone the DINOv3 repository:
```bash
git clone https://github.com/facebookresearch/dinov3.git
```
## Config

All experiment settings live in `config.yaml`.

- Edit dataset paths, checkpoints, and model defaults there.


## Run

```bash
export DINO_EXPERIMENT="gastric_lite_lora_full"
python train_lite.py
export DINO_EXPERIMENT="seed_lite_lora_full"
python train_lite.py
export DINO_EXPERIMENT="gcss_lite_lora_full"
python train_lite.py
export DINO_EXPERIMENT="gcps_lite_lora_full"
python gcps_lite_lora_full.py
export DINO_EXPERIMENT="glas_lite_lora_full"
python train_lite.py
```


