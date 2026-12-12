# qcs-bench

Public models × Qualcomm silicon, measured the same way every time. Answers two questions: which model to pick, and how fast it runs on your QCS / Snapdragon chip.

Sister repo of [rk-bench](https://github.com/anguoyang/rk-bench), same rules: one measurement protocol, one JSON source of truth, failures recorded as UNKNOWN, never filled in.

**The evidence:** 39 models across 13 task categories, measured on two devices under one protocol. Every cell carries its Workbench job ID; a cell that fails is recorded as UNKNOWN with the reason, never filled in from another cell.

## Leaderboard

### YOLOv11-N (Ultralytics, AGPL-3.0 — benchmark reference only, not shipped as a recipe)

Input 1x3x640x640 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | tflite | float | 134.70 ms | 19/343 | — DynamicConv2D falls back to CPU
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | w8a8 | 5.03 ms | 341/341 | — compile jprdr9kkg / profile jgk01dnv5
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | w8a16 | — ms | — | — Root cause confirmed by Qualcomm maintainer (ai-hub-models #364, 2026-11-19): w8a16 compile emitted int16xint16 matmul kernels, which have no kernel on Hexagon v68 (RB3 Gen 2); diagnostic '[4294967295] has incorrect Value 68, expected >= 73'. w8a16 unsupported for this model on RB3 Gen 2; use w8a8 instead. compile job jp1193rnp (bare 'exit code 14' in job result)
| Dragonwing RB3 Gen 2 Vision Kit | qnn_dlc | float | — ms | — | — UNKNOWN: compose failed on device
| Samsung Galaxy S25 | tflite | float | 2.94 ms | — | — all NPU
| Samsung Galaxy S25 | precompiled_qnn_onnx | float | 2.97 ms | — | — all NPU

### NanoDet-Plus-m 416 (Apache-2.0) — recipe: huggingface.co/anguoyang/nanodet

Input 1x3x416x416 · COCO mAP 30.4

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | tflite | float | 90.00 ms | 60/352 | — 60 NPU + 123 GPU + 169 CPU fallback layers; profile jgd49eorg
| Dragonwing RB3 Gen 2 Vision Kit | tflite | w8a8 | 6.47 ms / 7.61 ms | 439/439 | — compile jgow04lkp / profile jgk0mxj25; quantized model mn0xxo2pz
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | w8a8 | — ms | — | — UNKNOWN: Workbench rejected the quantized graph — float tensor /distribution_project/... remains (GFL decode arithmetic not quantized by the Hub quantizer), compile jprdqn07g
| Samsung Galaxy S25 | tflite | float | 1.47 ms | 352/352 | — all NPU
| Samsung Galaxy S25 | precompiled_qnn_onnx | w8a8 | 1.39 ms / 1.40 ms | 324/324 | — compile jp2d6vwq5

### DAMO-YOLO-S (TinyNAS L25, 640) - published at huggingface.co/anguoyang/damoyolo: the accuracy pick of this bench (+1.9 COCO mAP over the official YOLOv8-S recipe), w8a8 fully NPU-resident on both devices; ~2-3x slower than YOLOv8-S on the same silicon (latency table is the trade-off, in the open). Upstream checkpoint host is dead (OSS bucket gone); the recipe pins an HF mirror of the same file, sha256-verified

Input 1x3x640x640 · COCO mAP 46.8

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | tflite | float | 180.35 ms / 238.80 ms | 26/186 | — 138 GPU + 22 CPU fallback layers; profile jpxznzn95
| Dragonwing RB3 Gen 2 Vision Kit | tflite | w8a8 | 15.62 ms / 17.82 ms | 214/214 | — quantize j578040lp, quantized model mq3eed2p6; profile j5mlqm1yg
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | w8a8 | 13.27 ms / 14.78 ms | 231/231 | — profile jpyyr20rp
| Samsung Galaxy S25 | tflite | float | 7.88 ms / 7.94 ms | 186/186 | — all NPU; profile jpenk831p
| Samsung Galaxy S25 | tflite | w8a8 | 6.13 ms / 6.49 ms | 214/214 | — profile jpvnv90kg
| Samsung Galaxy S25 | precompiled_qnn_onnx | w8a8 | 2.43 ms / 2.46 ms | 234/234 | — profile j5ml3d6dg

### YOLOv8-S (Ultralytics, AGPL-3.0 — benchmark reference only, not shipped as a recipe); official Qualcomm AI Hub Models baseline

Input 1x3x640x640 · COCO mAP 44.9

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | tflite | float | 62.35 ms / 83.19 ms | 13/259 | — 13 NPU + 224 GPU + 22 CPU fallback layers; compile jgz0r4445 / profile j578x77np
| Dragonwing RB3 Gen 2 Vision Kit | tflite | w8a8 | 5.04 ms / 6.81 ms | 286/286 | — compile jgz0r4m45 / profile j578x74np; quantized model mmx7eekly
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | w8a8 | 6.00 ms / 6.69 ms | 285/285 | — compile jg9qwx7qp / profile jgz0r4665
| Samsung Galaxy S25 | tflite | float | 2.66 ms / 2.72 ms | 259/259 | — all NPU; compile jgdmo2erg / profile j5ml386dg
| Samsung Galaxy S25 | tflite | w8a8 | 0.92 ms / 0.95 ms | 286/286 | — compile jpenky4vp / profile jpyy6mvlp
| Samsung Galaxy S25 | precompiled_qnn_onnx | w8a8 | 1.25 ms / 1.29 ms | 288/288 | — compile jpyy6mm0p / profile jp1me6nnp

### PicoDet-M 416 (PaddleDetection, Apache-2.0) - recipe NOT published: wins COCO mAP vs NanoDet (34.4 vs 30.4) and the RB3 float cell, but its w8a8 graph falls back to CPU on RB3 and runs ~18x slower than NanoDet on the headline path; recorded for honesty. Graph exported with export.nms=false (the stock NMS-in-graph export failed all six cells: TFLite unknown-rank, QNN subgraph split)

Input 1x3x416x416 · COCO mAP 34.4

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | tflite | float | 42.20 ms / 51.94 ms | 14/287 | — 14 NPU + 256 GPU + 17 CPU layers; profile jp42v0e8g
| Dragonwing RB3 Gen 2 Vision Kit | tflite | w8a8 | 120.69 ms / 155.84 ms | 496/696 | — 496 NPU + 192 CPU + 8 GPU - CPU fallback makes w8a8 SLOWER than its own float path; quantize j5ml3yeyg, quantized model mm5dejoyk; profile jgj8lnqx5
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | w8a8 | — ms | — | — UNKNOWN: compile jp2zmk7xp failed - a BatchNormalization fused-bias tensor was left in floating point, not supported by the targeted device (same failure family as NanoDet QNN rejection)
| Samsung Galaxy S25 | tflite | float | 1.96 ms / 1.99 ms | 287/287 | — all NPU; profile j5wr9evmp
| Samsung Galaxy S25 | tflite | w8a8 | 2.42 ms / 2.44 ms | 696/696 | — all NPU; profile jp1m827lp
| Samsung Galaxy S25 | precompiled_qnn_onnx | w8a8 | 2.30 ms / 2.33 ms | 570/570 | — all NPU; profile jp3rmny3p

### Nomic Embed Text v1 (nomic-ai, Apache-2.0) — text embedding, 512-d

Input 1x128 tokens · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 423.89 ms | — | — First public RB3 measurement (no RB3 entry in upstream perf.yaml 0.66.0). compile jgkkk30ng / profile j5600n0y5. HF card anguoyang/nomic-embed-text-qcs6490

### NetVLAD (VGG16-based, MIT) — image retrieval, 32768-d descriptor

Input 1x3x480x640 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 218.88 ms | — | — First public RB3 measurement (no RB3 entry in upstream perf.yaml 0.66.0). compile j5781q3vp / profile jp426z08g. HF card anguoyang/netvlad-qcs6490

### all-MiniLM-L6-v2 (sentence-transformers, Apache-2.0) — text embedding, 384-d

Input 1x128 tokens · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 39.62 ms | — | — First public RB3 measurement (no RB3 entry in upstream perf.yaml 0.66.0; the RB3 string there is only a supported-devices list entry). compile jp8kdoxzp / profile jgkkwz4yg. HF card anguoyang/minilm-v2-qcs6490

### EfficientNet-Lite4 (Google, Apache-2.0) — image classification, 1000 classes

Input 1x3x300x300 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 28.01 ms | — | — First public RB3 measurement (no RB3 entry in upstream perf.yaml 0.66.0). Breadth-sweep mop-up round after NCHW harness fix. compile jpvn8mdmg / profile jg9qr2mvp. HF card anguoyang/efficientnet-lite4-qcs6490

### DeepLabV3+ MobileNet (MIT) — semantic segmentation

Input 1x3x520x520 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 154.73 ms | — | — compile jpr7rdm0g / profile jp2z1dqrp. Independent fp32-protocol measurement (breadth sweep). Upstream perf.yaml has quantized RB3 entries (w8a8 TFLite 16.8 ms); not directly comparable. HF card anguoyang/deeplabv3-plus-mobilenet-qcs6490

### Depth Anything V2 (MIT) — monocular depth estimation

Input 1x3x518x518 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 1589.58 ms | — | — compile jp2z1d8rp / profile jpyyl2e8p. Independent fp32-protocol measurement (breadth sweep). Upstream perf.yaml has RB3 entries for other precisions/runtimes (fastest 85.6 ms); not directly comparable. HF card anguoyang/depth-anything-v2-qcs6490

### MoveNet (Apache-2.0) — single-pose estimation, 17 keypoints

Input 1x3x192x192 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 17.73 ms | — | — compile j5ml7lx9g / profile jgnw4wvqg. Independent fp32-protocol measurement (breadth sweep). Upstream perf.yaml has quantized RB3 entries. HF card anguoyang/movenet-qcs6490

### SESR-M5 (BSD-3-Clause) — 4x super-resolution

Input 1x3x128x128 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 40.36 ms | — | — compile j5wrkrwmp / profile jg9qrq08p. Independent fp32-protocol measurement (breadth sweep). Upstream perf.yaml has quantized RB3 entries. HF card anguoyang/sesr-m5-qcs6490

### TrOCR (MIT) — OCR, handwritten text recognition (encoder-decoder)

Input 1x3x384x384 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 476.15 ms | — | — compile jgkk1kqvg / profile j5qdndreg. First public RB3 measurement (no RB3 entry in upstream perf.yaml 0.66.0). HF card anguoyang/trocr-qcs6490

### PoseNet MobileNet (Apache-2.0) — pose estimation, 17 keypoints

Input 1x3x513x257 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 22.98 ms | — | — Independent fp32-protocol measurement (breadth sweep mop-up). Upstream perf.yaml has quantized RB3 entries. compile j5qdjn6og / profile jglqjd4mp. HF card anguoyang/posenet-mobilenet-qcs6490

### QuickSRNet Medium (BSD-3-Clause) — 4x super-resolution

Input 1x3x128x128 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 12.93 ms | — | — Independent fp32-protocol measurement (breadth sweep mop-up). Upstream perf.yaml has quantized RB3 entries. compile j5qdjnreg / profile jglqjd22p. HF card anguoyang/quicksrnet-medium-qcs6490

### Real-ESRGAN x4plus (BSD-3-Clause) — 4x super-resolution (GAN)

Input 1x3x128x128 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 1639.81 ms | — | — Independent fp32-protocol measurement (breadth sweep mop-up). Upstream perf.yaml has quantized RB3 entries. compile jgkkj13vg / profile j560kxnn5. HF card anguoyang/real-esrgan-x4plus-qcs6490

### SegFormer Base (Apache-2.0) — semantic segmentation, 150 classes

Input 1x3x512x512 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 97.60 ms | — | — Independent fp32-protocol measurement (breadth sweep mop-up). Upstream perf.yaml has quantized RB3 entries. compile j578qmvqp / profile j5mlj7vyg. HF card anguoyang/segformer-base-qcs6490

### OpenAI CLIP ViT-B/32 (MIT) — multimodal retrieval (image-text)

Input 1x3x224x224 + 1x5x77 tokens · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 964.06 ms | — | — Independent fp32-protocol measurement (breadth sweep mop-up). Upstream perf.yaml has an RB3 entry. compile jg9qv1nwp / profile jgdmw91rg. HF card anguoyang/openai-clip-qcs6490

### EasyOCR (Apache-2.0) — OCR, scene-text detection + recognition (combined graph)

Input 1x3x608x800 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 515.11 ms | — | — compile j57839o9p / profile jp4203e1g. Independent measurement under uniform fp32 protocol; upstream perf.yaml has per-component RB3 entries (W8A8 TFLite: detector 52.9 ms NPU, recognizer 159.1 ms all-CPU), not directly comparable. HF card anguoyang/easyocr-qcs6490

### MiDaS (MIT) — monocular depth estimation (small)

Input 1x3x256x256 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 36.57 ms | — | — compile jpx8kxd35 / profile j5m1n8dd5. Independent measurement under uniform fp32 protocol; upstream perf.yaml has RB3 entries under W8A8 (3.9-4.3 ms by runtime), not directly comparable. HF card anguoyang/midas-qcs6490

### SigLIP2 image encoder (Google, Apache-2.0) — image-text retrieval, 768-d image embedding

Input 1x3x224x224 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 476.96 ms | — | — Independent measurement under uniform fp32 protocol (image encoder only). Upstream perf.yaml 0.66.0 has an RB3 entry for the image encoder under W8A16 (18.5 ms, ONNX runtime), not directly comparable. compile jp084jjn5 / profile jp3ln97np. HF card anguoyang/siglip2-qcs6490

### MobileNetV3-Small (pytorch/vision, BSD-3-Clause) — image classification, 1000 classes

Input 1x3x224x224 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 3.74 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jgnd04orp / profile jp1k29v2g. HF card anguoyang/mobilenet-v3-small-qcs6490

### DenseNet-121 (pytorch/vision, BSD-3-Clause) — image classification, 1000 classes

Input 1x3x224x224 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 38.41 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jprm4r8eg / profile jgl90d6lg. HF card anguoyang/densenet121-qcs6490

### Cross-view Transformers CVT (MIT) — BEV map-view semantic segmentation, 6-camera input

Input 6 cameras 1x3x224x480 + intrinsics/extrinsics · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 1404.23 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jgl90dqmg / profile jpe0rqnvg. HF card anguoyang/cvt-qcs6490

### DETR-ResNet50 (Facebook, Apache-2.0) — end-to-end object detection, 100 queries

Input 1x3x640x640 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 414.87 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jp2q72m4p / profile jp8d3l7x5. HF card anguoyang/detr-resnet50-qcs6490

### DDRNet-23-slim (MIT) — real-time semantic segmentation, 19 classes (Cityscapes)

Input 1x3x1024x2048 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 219.79 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jgl90j08g / profile jpvy1j1jp. HF card anguoyang/ddrnet23-slim-qcs6490

### ESRGAN (Apache-2.0) — 4x super-resolution

Input 1x3x128x128 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 1638.12 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile j5693kq05 / profile jp3l4yqlp. HF card anguoyang/esrgan-qcs6490

### Depth Anything V3 (Apache-2.0) — monocular depth estimation

Input 1x3x518x518 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 1709.09 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jp8dw7mq5 / profile j5qx92rep. HF card anguoyang/depth-anything-v3-qcs6490

### RepViT (Apache-2.0) — image classification, 1000 classes

Input 1x3x224x224 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 36.28 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jgdy7v2lg / profile jp46jw1l5. HF card anguoyang/repvit-qcs6490

### MediaPipe Hand Detection (Google, Apache-2.0) — palm detector, front-end of the hand pose pipeline

Input 1x3x256x256 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 26.89 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jp08ek095 / profile jp8dw8yk5. HF card anguoyang/mediapipe-hand-qcs6490

### ConvNeXt V2 Base (Meta, Apache-2.0)

Input 1x3x224x224 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 125.44 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jpvy9qzmp / profile jpe0lo40g. HF card anguoyang/convnext-v2-base-qcs6490

### D-FINE (Apache-2.0) — real-time object detector

Input 1x3x640x640 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 214.34 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile j571729l5 / profile jpx8d9x15. HF card anguoyang/dfine-qcs6490

### ELECTRA BERT Base Discriminator, Google (Apache-2.0)

Input 1x384 tokens + mask · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 983.88 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jgdyznmrg / profile j5w01wrmp. HF card anguoyang/electra-bert-base-discrim-google-qcs6490

### YamNet (Google, MIT) — audio event classification

Input 1x1x96x64 log-mel · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 2.18 ms | — | — Independent RB3 measurement under a uniform fp32 protocol. Upstream perf.yaml lists RB3 entries (0.505-0.713 ms, TFLite/QNN-DLC paths); different runtime path, not directly comparable. compile jgkw973yg / profile j5qxme37p. HF card anguoyang/yamnet-qcs6490

### MobileSAM image encoder (Apache-2.0) — exported graph is the image-encoder part

Input 1x3x1024x1024 · COCO mAP —

| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | precompiled_qnn_onnx | float | 1482.19 ms | — | — First public RB3 measurement (no RB3 Gen 2 entry in upstream perf.yaml 0.66.0). compile jgkw97yog / profile j5qxme2mp. HF card anguoyang/mobilesam-qcs6490

## GenAI — LLMs on device

Tokens per second measured on real devices via Qualcomm AI Hub Workbench profile jobs. Runtime labels the execution path (genie = QNN/Genie context binary; geniex_llamacpp = GGUF via llama.cpp) — they are different stacks and are never merged into one number.

### Qwen3-0.6B (LLM)

Checkpoint DEFAULT_W4A16 official pre-quantized

Model card: [huggingface.co/anguoyang/qwen3-0.6b-qcs6490](https://huggingface.co/anguoyang/qwen3-0.6b-qcs6490)

| Device | Runtime | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | genie | 1555.00 | 24.60 | 82.00 | ([job](https://workbench.aihub.qualcomm.com/jobs/jp42mo62g/)) — MEASURED 2026-11-14 on real RB3 Gen 2 silicon. Method: manual API chain bypassing the #366 client bug - 4 graph compiles (jpvne7nmg, j560rmdn5, jp3rx7lxp, jgkkokv2g), link jp42m292g, per-graph profiles (prompt 82,308 us/128 tok = embedding 392 + transformer 81,916, job jp42mo62g; decode 40,721 us/tok = 249 + 40,472, job j560rjxn5). Graph-profile derived, w4a16, context 512 - first public QCS6490 GenAI numbers.
| Samsung Galaxy S25 | genie | UNKNOWN | UNKNOWN | UNKNOWN | ([job](https://workbench.aihub.qualcomm.com/jobs/jp2z70o4p/)) — Identical compile rejection on the officially supported flagship - device-independent
| Dragonwing RB3 Gen 2 Vision Kit | geniex_llamacpp | UNKNOWN | UNKNOWN | UNKNOWN | — Unreachable in 0.66.0: q4_0 declared in supported_precisions but no quantization recipe ships (qualcomm/ai-hub-models#367)

### Llama 3.2 1B Instruct (LLM)

Checkpoint DEFAULT_W4A16 (official AIMET encodings v6 + local ONNX export/split)

Model card: [huggingface.co/anguoyang/llama-3.2-1b-qcs6490](https://huggingface.co/anguoyang/llama-3.2-1b-qcs6490)

| Device | Runtime | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | genie | 1024.00 | 16.40 | 125.00 | ([job](https://workbench.aihub.qualcomm.com/jobs/jp1mv6vkp/)) — MEASURED 2026-11-15 on real RB3 Gen 2 silicon. Method: manual API chain (same #366-workaround family as the Qwen3-0.6B entry) - source uploads mqkkv033z/mq8kd5e2j/mqy3vr60v, 6 graph compiles (jg9qxxnwp, j5wr116mp, jg9qxx08p, jpyy77zlp, jgz044v45, jpr7nnovg), link jpvn9997g -> context binary mqkkv012k, per-graph profiles: prefill 125,020 us/128 tok = 384 + 46,614 + 78,022 (jobs jgz044l65, jp8k413qp, jp1mv6vkp); decode 61,063 us/tok = 155 + 20,679 + 40,229 (jobs jgkk9912g, j5mld84yg, jpvn9777g). Graph-profile derived, not a Genie end-to-end run; w4a16, context 512. First public QCS6490 measurement for this model. Unlike Qwen3, the Llama family ships no pre-quantized zip: official encodings + local ONNX export split into 3 parts from FP weights (export path requires torch<2.11, pinned per model requirements). FP weights bit-identical to the gated meta-llama repo (model.safetensors sha256 1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f), sourced via the unsloth mirror because the hub account is not on the gated repo's authorized list.

### InternVL3.5-2B (VLM)

Checkpoint w4a16 official AOT asset (fp16mix)

Model card: [huggingface.co/anguoyang/internvl3.5-2b-qcs6490](https://huggingface.co/anguoyang/internvl3.5-2b-qcs6490)

| Device | Runtime | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |
|---|---|---|---|---|
| Dragonwing RB3 Gen 2 Vision Kit | genie | UNKNOWN | UNKNOWN | UNKNOWN | ([job](https://workbench.aihub.qualcomm.com/jobs/jp42392vg/)) — MEASURED 2026-11-16 on real RB3 Gen 2 silicon, per-graph AI Hub profiles (estimated_inference_time), w4a16, context 512, manual API chain. Text backbone = 4 parts x 2 graphs. Prompt ar128 (us per 128 tok): part2 68,980 (job jp42392vg), part3 69,011 (jp1m66z8p), part4 36,122 (jgj8qql15). Decode ar1 (us per tok): part2 20,224 (jp423ymqg), part3 20,300 (jp3r6z6xp), part4 22,291 (jp0x6ov0p). PART 1 (layers 0-8) AND THE VISION ENCODER COULD NOT BE PROFILED: all 9 compiles succeed, but on-device QnnModel_composeGraphsFromDlc fails with MODEL_GRAPH_ERROR for part1 both graphs (5 attempts) and the vision encoder (3 attempts); linking the text graphs fails naming FP32 tensor '/model/model/layers.2/mlp/down_proj/Conv_bias' as not supported by the targeted device. Recompiling part1 with -O1 instead of -O0 (job jp1m6kvnp) does not change the compose failure, ruling out compile options. Maintainer clarification (qualcomm/ai-hub-models #369, 2026-11-16): the FP32 layer is intentional, kept in floating point to improve output quality; RB3 Gen 2 only supports integer math and was never a supported device for this model - an intentional mixed-precision design incompatible with the RB3 integer-only path, not an asset defect. Full-model prefill/decode therefore UNKNOWN; measured parts 2-4 alone sum to prompt 174,113 us and decode 62,815 us/tok. First public QCS6490 attempt for this VLM.

## Why the same model can be 27x faster

YOLOv11-N on the RB3 (QCS6490): 134.7 ms with the default TFLite float path, 5.03 ms with w8a8 + precompiled QNN — same model, same chip. Most published numbers are the slow path. This repo exists so you pick the fast one on purpose.

## Evaluation requests

Need a model measured on QCS6490 for your own product, or help reproducing a number published here? Evaluation requests: https://forwarddeployedge.com/packs/services/#section-0 (handled by MicroMotion Labs, https://github.com/micromotion-labs)

## Measurement protocol (v1.0)

- Devices: Dragonwing RB3 Gen 2 Vision Kit (QCS6490), Samsung Galaxy S25 (Snapdragon 8 Elite (SM8750)), via Qualcomm AI Hub Workbench cloud devices.
- Runtimes: tflite, precompiled_qnn_onnx; precisions: float, w8a8.
- Workbench profile job, ~100 inference runs per cell; latency shown as profile estimate (first/min run) and median over the run list
- 23 real COCO val2017 images, squash-resized to model input, RGB float32 [0,1]; same set for every quantized model
- a cell that does not compile or profile is recorded as UNKNOWN with the job id and the failure text, never filled in from another cell
- Layer split: per-layer compute_unit from the profile JSON (NPU/GPU/CPU).

## Related projects

- [rk-bench](https://github.com/anguoyang/rk-bench) — the flagship leaderboard: RK3588 latency table plus the cross-chip GenAI table (RK3588 + QCS6490), failures included
- [qcs-model-zoo](https://github.com/anguoyang/qcs-model-zoo) — index of every measured model card on Hugging Face
- [qcs-doctor](https://github.com/anguoyang/qcs-doctor) — pre-flight checks for the Qualcomm AI Hub conversion path, built from these failure records
