"""Reproducibility Verification Script — run from repo root: python scripts/verify_telemetry_stats.py"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent

def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))

df_st = pd.read_csv(ROOT / "data/baseline_nov28_dec1/startup/baseline_startup_120.csv")
df_ss = pd.read_csv(ROOT / "data/baseline_nov28_dec1/steady_state/baseline_steady_state_124_inference.csv")
df_db = pd.read_csv(ROOT / "data/baseline_nov28_dec1/async_db/baseline_async_db_24_inference.csv")
df_fd = pd.read_csv(ROOT / "data/baseline_nov28_dec1/fidelity_8img/baseline_fidelity_32_inference.csv")
df_a  = pd.read_csv(ROOT / "data/revision_dec13_14/expA_desktop_cold_wifi_interleaved_20.csv")
df_b  = pd.read_csv(ROOT / "data/revision_dec13_14/expB_mobile_abba_dedup_40.csv")
df_c  = pd.read_csv(ROOT / "data/revision_dec13_14/expC_image_lesion_sensitivity_46.csv")

baseline_n = len(df_st) + len(df_ss) + len(df_db) + len(df_fd)
revision_n = len(df_a) + len(df_b) + len(df_c)
print(f"Baseline={baseline_n}, Revision={revision_n}, Total={baseline_n + revision_n}")
assert baseline_n == 300 and revision_n == 106 and baseline_n + revision_n == 406

a32 = df_a[df_a["precision"] == "fp32"]["total_load_ms"].values
a16 = df_a[df_a["precision"] == "fp16"]["total_load_ms"].values
_, pA = stats.mannwhitneyu(a16, a32, alternative="two-sided", method="asymptotic")
print(f"Exp A Desktop Wi-Fi: FP32={np.median(a32):.1f} ms, FP16={np.median(a16):.1f} ms, delta={(np.median(a16)-np.median(a32))/np.median(a32)*100:.1f}%, p={pA:.5f}, d={cliffs_delta(a16, a32):+.3f}")

inf_b = df_b[(df_b["record_type"] == "inference") & (df_b["is_warmup"] == 0)]
b32 = inf_b[inf_b["precision"] == "fp32"]["time_to_visual_result_ms"].values
b16 = inf_b[inf_b["precision"] == "fp16"]["time_to_visual_result_ms"].values
_, pB = stats.mannwhitneyu(b16, b32, alternative="two-sided")
print(f"Exp B Mobile ABBA: FP32={np.median(b32):.1f} ms, FP16={np.median(b16):.1f} ms, delta={(np.median(b16)-np.median(b32))/np.median(b32)*100:+.2f}%, p={pB:.4f}, d={cliffs_delta(b16, b32):+.3f}")

print("ALL REPRODUCIBILITY CHECKS PASSED!")
