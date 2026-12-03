# Phase 2 results

## mIoU (reproduced / published / delta)

| Method | voc21 | voc20 | context60 | context59 | coco_stuff | coco_object | ade20k | cityscapes |
|---|---|---|---|---|---|---|---|---|
| grace_all | 61.2 / - / - | - / - / - | 36.7 / - / - | - / - / - | 26.5 / - / - | - / - / - | 20.2 / - / - | 38.1 / - / - |
| grace_none | 54.7 / - / - | - / - / - | 32.6 / - / - | - / - / - | 23.5 / - / - | - / - / - | 18.2 / - / - | 33.5 / - / - |
| naclip | 58.9 / 58.9 / -0.01 | - / 79.7 / - | 33.4 / 32.2 / 1.17 | - / 35.2 / - | 23.3 / 23.3 / 0.00 | - / 33.2 / - | 17.4 / 17.4 / 0.02 | 35.5 / 35.5 / -0.01 |
| proxyclip | 61.2 / 61.3 / -0.06 | 80.3 / 80.3 / 0.03 | 36.7 / 35.3 / 1.40 | 39.3 / 39.1 / 0.22 | 26.5 / 26.5 / 0.03 | 37.5 / 37.5 / 0.04 | 20.2 / 20.2 / -0.03 | 38.1 / 38.1 / -0.03 |
| sclip | 59.6 / 59.1 / 0.53 | - / 80.4 / - | 32.6 / 30.4 / 2.20 | - / 34.2 / - | - / 22.4 / - | - / 30.5 / - | 16.5 / 16.1 / 0.36 | - / 32.2 / - |

## Shared pipeline vs official

- voc21: grace refine=all 61.24 vs ProxyCLIP 61.24 (+0.00) OK
- voc21: grace refine=none 54.70 vs NACLIP official 58.89 (-4.19); a gap is expected (different protocol), explain it
- context60: grace refine=all 36.70 vs ProxyCLIP 36.70 (+0.00) OK
- context60: grace refine=none 32.57 vs NACLIP official 33.37 (-0.80); a gap is expected (different protocol), explain it
- coco_stuff: grace refine=all 26.53 vs ProxyCLIP 26.53 (+0.00) OK
- coco_stuff: grace refine=none 23.51 vs NACLIP official 23.30 (+0.21); a gap is expected (different protocol), explain it
- ade20k: grace refine=all 20.17 vs ProxyCLIP 20.17 (+0.00) OK
- ade20k: grace refine=none 18.22 vs NACLIP official 17.42 (+0.80); a gap is expected (different protocol), explain it
- cityscapes: grace refine=all 38.07 vs ProxyCLIP 38.07 (+0.00) OK
- cityscapes: grace refine=none 33.52 vs NACLIP official 35.49 (-1.97); a gap is expected (different protocol), explain it

## Cost per image (fvcore-convention GFLOPs, median ms)

| Setting | GPU | windows | trunk | base | vfm | proxy | refine none | refine all | official ProxyCLIP | max saving (GFLOPs) |
|---|---|---|---|---|---|---|---|---|---|---|
| ade20k_dino | NVIDIA A100-PCIE-40GB | 8 | 310.4 / 13.2ms | 6.2 / 0.7ms | 1662.1 / 90.8ms | 53.3 / 15.4ms | 317.1 / 18.4ms | 2032.4 / 125.3ms | 2026.4 / 211.3ms | 0.844 |
| ade20k_dinov2 | NVIDIA A100-PCIE-40GB | 8 | 310.4 / 13.2ms | 6.2 / 0.7ms | 447.1 / 17.9ms | 9.0 / 9.4ms | 317.1 / 18.2ms | 773.1 / 45.8ms | 767.1 / 130.1ms | 0.590 |
| cityscapes_dino | NVIDIA A100-PCIE-40GB | 21 | 346.0 / 11.2ms | 5.4 / 0.5ms | 1642.7 / 57.3ms | 36.3 / 20.7ms | 351.4 / 13.7ms | 2030.4 / 92.6ms | 2025.1 / 297.2ms | 0.827 |
| cityscapes_dinov2 | NVIDIA A100-PCIE-40GB | 21 | 346.0 / 11.1ms | 5.4 / 0.5ms | 494.8 / 18.6ms | 7.5 / 10.1ms | 351.4 / 13.6ms | 853.8 / 42.3ms | 848.4 / 287.2ms | 0.588 |
| coco_stuff_dino | NVIDIA A100-PCIE-40GB | 2 | 77.6 / 6.1ms | 1.5 / 0.4ms | 415.5 / 27.9ms | 13.4 / 3.6ms | 79.3 / 8.1ms | 508.2 / 40.0ms | 506.7 / 55.9ms | 0.844 |
| coco_stuff_dinov2 | NVIDIA A100-PCIE-40GB | 2 | 77.6 / 6.0ms | 1.5 / 0.4ms | 111.8 / 8.2ms | 2.3 / 2.6ms | 79.3 / 8.0ms | 193.3 / 19.1ms | 191.9 / 33.8ms | 0.590 |
| context60_dino | NVIDIA A100-PCIE-40GB | 2 | 77.6 / 6.0ms | 1.5 / 0.4ms | 415.5 / 27.9ms | 13.2 / 3.6ms | 79.1 / 7.2ms | 507.8 / 38.8ms | 506.4 / 55.2ms | 0.844 |
| context60_dinov2 | NVIDIA A100-PCIE-40GB | 2 | 77.6 / 5.9ms | 1.5 / 0.4ms | 111.8 / 8.2ms | 2.2 / 2.6ms | 79.1 / 7.1ms | 193.1 / 18.2ms | 191.6 / 31.2ms | 0.590 |
| voc21_dino | NVIDIA A100-PCIE-40GB | 2 | 77.6 / 6.0ms | 1.5 / 0.4ms | 415.5 / 27.8ms | 13.1 / 3.6ms | 79.1 / 7.0ms | 507.8 / 38.6ms | 506.3 / 52.6ms | 0.844 |
| voc21_dinov2 | NVIDIA A100-PCIE-40GB | 2 | 77.6 / 6.1ms | 1.5 / 0.5ms | 111.8 / 8.2ms | 2.2 / 2.6ms | 79.1 / 7.2ms | 193.1 / 18.3ms | 191.6 / 31.5ms | 0.590 |

## Gaps to investigate

- naclip on context60: +1.17 vs published, investigate (b04)
- proxyclip on context60: +1.40 vs published, investigate (b04)
- sclip on context60: +2.20 vs published, investigate (b04)
