# Strise In-Browser YOLOv12s Benchmark & Evaluation Artifact Repository

Open-access telemetry logs, OS/ADB hardware snapshots, dataset metadata, deployed direct-bilinear accuracy outputs, confusion matrices, and verification scripts accompanying:

> *"In-Browser YOLOv12s for Strawberry Disease Detection: Latency Decomposition and Cold-Start Analysis"*  
> *(Anonymized for double-blind peer review)*

## Contents
- `data/baseline_nov28_dec1/` — 300 baseline browser telemetry records (Nov 28–Dec 1, 2026): 120 startup (`model_load`), 124 steady-state inference, 24 async DB persistence, and 32 eight-image browser fidelity runs.
- `data/revision_dec13_14/` — 106 deduplicated follow-up browser records (Dec 13–14, 2026) across interleaved Desktop cold Wi-Fi (`n=20`, 0x HTTP 304), counterbalanced Mobile ABBA with 90 s cool-downs (`n=40` deduplicated; `raw=52` archived for transparency), and 4-image resolution/lesion sensitivity (`n=46`), plus 14 Windows PowerShell/ADB hardware snapshots.
- `data/accuracy_and_dataset/` — Roboflow v5 split distribution (4,918 images; 11,142 instances, CC BY 4.0), deployed direct-bilinear mAP and per-class AP with 95% paired bootstrap CIs (`B=1,000`), and confusion matrix counts (`conf>=0.25`, `IoU>=0.45`).
- `scripts/verify_telemetry_stats.py` — Automated verification of all record counts and headline statistics.

## Verified Deployed TFLite SHA-256 Checksums
- FP32 (`35.07 MiB` decoded; `32.19 MiB` HTTP): `70ea2b2bdb20e6d45eaed61bf17e9ec2991aea8cb864700f70f249dd88fef906`
- FP16 (`17.71 MiB` decoded; `16.16 MiB` HTTP): `9d54ad43686c0ae7f4ee91eba7500d71e72537661a25d8bcd3192bb8aa9486ce`

## Public Dataset
`https://universe.roboflow.com/capstone-ta/strawberry-disease-detection-dataset-utogk/dataset/5`
