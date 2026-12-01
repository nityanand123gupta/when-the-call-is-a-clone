# Final Evaluation Summary — 2026-12-01

## Baseline validation (frame-level GMM vs published)

| Feature | Ours | Published | Gap |
|---|---|---|---|
| cqcc20 | 7.91% | 9.57% | -1.66 pp |
| cqcc30 | 8.97% | 9.57% | -0.60 pp |

## All systems, all three tiers

| System | Feature | Dev | Tier 1 lab | Tier 2 wild | Tier 3 phone | T1→T2 | T2→T3 |
|---|---|---|---|---|---|---|---|
| frame-GMM | cqcc20 | 0.21% | 7.91% | 49.21% | 70.24% | +41.3 | +21.0 |
| frame-GMM | cqcc30 | 0.04% | 8.97% | 54.99% | 70.93% | +46.0 | +15.9 |
| frame-GMM | mfcc | 8.60% | 13.57% | 35.54% | 42.92% | +22.0 | +7.4 |
| pooled-GMM | cqcc20 | 3.41% | 12.27% | 18.85% | 57.77% | +6.6 | +38.9 |
| pooled-GMM | cqcc30 | 1.22% | 12.63% | 21.62% | 52.76% | +9.0 | +31.1 |
| pooled-GMM | mfcc | 15.39% | 17.13% | 34.23% | 55.66% | +17.1 | +21.4 |
| pooled-SVM | cqcc20 | 0.59% | 12.51% | 85.23% | 33.09% | +72.7 | -52.1 |
| pooled-SVM | cqcc30 | 0.50% | 11.51% | 88.90% | 36.30% | +77.4 | -52.6 |
| pooled-SVM | mfcc | 10.94% | 14.97% | 47.94% | 51.37% | +33.0 | +3.4 |
| wav2vec2 | wav2vec2 | 0.13% | 0.64% | 19.85% | 28.48% | +19.2 | +8.6 |

An EER above 50% is not merely poor — the detector is systematically inverted, calling cloned audio real more confidently than it calls real audio real. A large negative T2→T3 change on an already-inverted system is therefore not recovery; it is loss of signal, walking back toward chance from the far side.