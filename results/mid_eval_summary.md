# Mid-Evaluation Summary — 2026-11-03

## Baseline validation (frame-level GMM vs published)

| Feature | Ours | Published | Gap |
|---|---|---|---|
| cqcc20 | 7.91% | 9.57% | -1.66 pp |
| cqcc30 | 8.97% | 9.57% | -0.60 pp |
| lfcc | 5.23% | 8.09% | -2.86 pp |

## All systems

| System | Feature | Dev | Tier 1 | Tier 2 | Delta |
|---|---|---|---|---|---|
| frame-GMM | cqcc20 | 0.21% | 7.91% | 49.21% | +41.3 |
| frame-GMM | cqcc30 | 0.04% | 8.97% | 54.99% | +46.0 |
| frame-GMM | lfcc | 0.04% | 5.23% | 64.91% | +59.7 |
| frame-GMM | mfcc | 8.60% | 13.57% | 35.54% | +22.0 |
| pooled-GMM | cqcc20 | 3.41% | 12.27% | 18.85% | +6.6 |
| pooled-GMM | cqcc30 | 1.22% | 12.63% | 21.62% | +9.0 |
| pooled-GMM | lfcc | 4.11% | 13.12% | 32.02% | +18.9 |
| pooled-GMM | mfcc | 15.39% | 17.13% | 34.23% | +17.1 |
| pooled-SVM | cqcc20 | 0.59% | 12.51% | 85.23% | +72.7 |
| pooled-SVM | cqcc30 | 0.50% | 11.51% | 88.90% | +77.4 |
| pooled-SVM | lfcc | 1.02% | 13.31% | 80.34% | +67.0 |
| pooled-SVM | mfcc | 10.94% | 14.97% | 47.94% | +33.0 |
| wav2vec2 | wav2vec2 | 0.13% | 0.64% | 19.85% | +19.2 |