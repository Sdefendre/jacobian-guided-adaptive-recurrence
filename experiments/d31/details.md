# D3.1 · Detailed comparisons

[Findings](README.md) · [Interactive results](results.html) · [Machine-readable summary](summary.json) · [Protocol](protocol.md)

## Every batch

These are milliseconds per request, mean ± sample standard deviation across eight fitted models sharing the batch. Each model contributes the median of ten full calls. Q counts scores ≤5, L counts scores ≤15. The GPU column lists the number of small cases sent by Flex8, Order8, Early8 and Step8 in that order. Fixed256 always sends 256. Switch8 sends the same grids as Order8.

| Session | Batch | Q | L | GPU F / O / E / S | Flex8 | Fixed256 | Order8 | Early8 | Step8 | Switch8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S128 | 128 | 256 | 128 / 128 / 128 / 128 | 4.98 ± 0.75 | 7.45 ± 0.37 | 4.86 ± 0.48 | 4.85 ± 0.52 | 5.08 ± 0.94 | 4.94 ± 0.61 |
| First | S512 | 128 | 640 | 128 / 128 / 128 / 128 | 7.42 ± 0.82 | 7.61 ± 0.57 | 7.30 ± 0.99 | 7.27 ± 0.98 | 7.24 ± 0.88 | 7.52 ± 0.84 |
| First | S704 | 128 | 832 | 128 / 128 / 128 / 128 | 8.23 ± 0.82 | 7.96 ± 0.54 | 8.37 ± 1.02 | 8.26 ± 0.79 | 8.37 ± 0.89 | 8.41 ± 0.85 |
| First | S768 | 128 | 896 | 128 / 128 / 128 / 192 | 8.57 ± 1.32 | 8.03 ± 0.90 | 8.60 ± 1.31 | 8.49 ± 1.34 | 8.26 ± 1.18 | 8.94 ± 1.32 |
| First | S800 | 128 | 928 | 128 / 128 / 128 / 192 | 8.20 ± 0.50 | 7.86 ± 0.38 | 8.24 ± 0.53 | 8.17 ± 0.50 | 7.88 ± 0.48 | 8.69 ± 0.55 |
| First | S831 | 128 | 959 | 128 / 128 / 128 / 192 | 9.02 ± 0.89 | 8.30 ± 0.82 | 8.92 ± 0.95 | 8.91 ± 0.98 | 8.56 ± 0.89 | 9.30 ± 1.06 |
| First | S832 | 128 | 960 | 128 / 128 / 256 / 192 | 8.68 ± 0.96 | 8.09 ± 0.79 | 8.81 ± 1.14 | 8.17 ± 0.99 | 8.34 ± 1.38 | 9.16 ± 1.19 |
| First | S833 | 127 | 961 | 64 / 64 / 256 / 192 | 9.20 ± 1.35 | 9.10 ± 0.56 | 9.07 ± 1.23 | 9.18 ± 0.57 | 8.68 ± 1.20 | 9.46 ± 1.03 |
| First | S864 | 128 | 992 | 128 / 128 / 256 / 192 | 9.03 ± 0.74 | 8.29 ± 0.65 | 9.21 ± 0.99 | 8.37 ± 0.66 | 8.50 ± 0.74 | 9.47 ± 0.94 |
| First | S895 | 128 | 1023 | 128 / 128 / 256 / 192 | 8.74 ± 0.64 | 8.01 ± 0.55 | 8.60 ± 0.59 | 8.01 ± 0.59 | 8.32 ± 0.68 | 9.22 ± 0.75 |
| First | S896 | 127 | 1024 | 64 / 256 / 256 / 256 | 9.28 ± 0.45 | 8.35 ± 0.51 | 8.35 ± 0.56 | 8.32 ± 0.38 | 8.27 ± 0.59 | 8.73 ± 0.48 |
| First | S1792 | 126 | 1920 | 64 / 256 / 256 / 256 | 14.11 ± 1.30 | 13.48 ± 1.05 | 13.59 ± 1.18 | 13.73 ± 1.30 | 13.49 ± 1.00 | 13.60 ± 1.26 |
| Second | S128 | 128 | 256 | 128 / 128 / 128 / 128 | 4.69 ± 0.51 | 7.49 ± 0.25 | 4.71 ± 0.58 | 4.68 ± 0.50 | 4.70 ± 0.49 | 4.87 ± 0.41 |
| Second | S512 | 128 | 640 | 128 / 128 / 128 / 128 | 6.76 ± 0.65 | 7.45 ± 0.26 | 6.88 ± 0.77 | 6.80 ± 0.66 | 6.83 ± 0.77 | 7.08 ± 0.54 |
| Second | S704 | 128 | 832 | 128 / 128 / 128 / 128 | 8.01 ± 0.94 | 7.92 ± 0.70 | 7.97 ± 1.11 | 7.95 ± 0.95 | 7.93 ± 0.88 | 8.18 ± 0.94 |
| Second | S768 | 127 | 896 | 64 / 64 / 64 / 192 | 8.34 ± 0.95 | 8.97 ± 0.62 | 8.40 ± 1.07 | 8.31 ± 0.78 | 8.00 ± 1.26 | 8.90 ± 1.04 |
| Second | S800 | 127 | 928 | 64 / 64 / 64 / 192 | 8.99 ± 1.89 | 9.67 ± 0.84 | 9.21 ± 1.94 | 9.26 ± 2.28 | 8.71 ± 1.74 | 9.71 ± 2.33 |
| Second | S831 | 128 | 959 | 128 / 128 / 128 / 192 | 7.92 ± 0.30 | 7.45 ± 0.22 | 8.17 ± 0.55 | 8.06 ± 0.32 | 7.89 ± 0.50 | 8.30 ± 0.33 |
| Second | S832 | 128 | 960 | 128 / 128 / 256 / 192 | 8.28 ± 0.35 | 7.67 ± 0.23 | 8.31 ± 0.51 | 7.80 ± 0.41 | 7.98 ± 0.47 | 8.67 ± 0.48 |
| Second | S833 | 127 | 961 | 64 / 64 / 256 / 192 | 8.43 ± 0.93 | 9.10 ± 0.35 | 8.38 ± 0.94 | 8.98 ± 0.22 | 7.90 ± 0.88 | 8.80 ± 0.65 |
| Second | S864 | 127 | 992 | 64 / 64 / 256 / 192 | 8.42 ± 0.52 | 9.44 ± 0.26 | 8.42 ± 0.56 | 9.40 ± 0.33 | 7.83 ± 0.43 | 8.78 ± 0.48 |
| Second | S895 | 127 | 1023 | 64 / 64 / 256 / 192 | 9.55 ± 2.27 | 9.75 ± 1.61 | 9.41 ± 1.95 | 9.52 ± 1.02 | 8.72 ± 1.72 | 9.73 ± 2.09 |
| Second | S896 | 127 | 1024 | 64 / 256 / 256 / 256 | 9.07 ± 1.74 | 10.04 ± 1.58 | 9.90 ± 1.27 | 9.90 ± 1.15 | 9.97 ± 1.49 | 9.93 ± 1.63 |
| Second | S1792 | 127 | 1920 | 64 / 256 / 256 / 256 | 13.17 ± 0.64 | 12.45 ± 0.54 | 12.62 ± 0.59 | 12.63 ± 0.55 | 12.61 ± 0.60 | 12.58 ± 0.68 |
| First | Pure slalom | 0 | 2048 | 0 / 256 / 256 / 256 | 15.46 ± 1.60 | 14.36 ± 1.64 | 14.24 ± 1.29 | 14.26 ± 1.52 | 13.96 ± 1.22 | 14.18 ± 1.63 |
| First | Half forks | 0 | 1024 | 0 / 256 / 256 / 256 | 9.81 ± 0.83 | 10.04 ± 0.30 | 10.10 ± 0.46 | 10.07 ± 0.42 | 10.11 ± 0.43 | 10.07 ± 0.34 |
| First | Low 64 | 64 | 1792 | 64 / 256 / 256 / 256 | 14.37 ± 1.35 | 12.93 ± 1.36 | 12.74 ± 1.34 | 12.69 ± 1.10 | 12.68 ± 1.20 | 13.18 ± 1.23 |
| First | Low 192 | 192 | 576 | 192 / 192 / 192 / 192 | 5.99 ± 0.33 | 7.46 ± 0.32 | 5.92 ± 0.25 | 5.90 ± 0.31 | 5.92 ± 0.31 | 6.15 ± 0.30 |
| First | Edge 255 | 254 | 1791 | 192 / 256 / 256 / 256 | 13.13 ± 1.68 | 12.75 ± 2.02 | 12.74 ± 1.78 | 12.86 ± 2.02 | 12.80 ± 2.00 | 13.20 ± 1.56 |
| First | Edge 256 | 256 | 1792 | 256 / 256 / 256 / 256 | 12.25 ± 1.33 | 12.46 ± 1.41 | 12.48 ± 1.52 | 12.57 ± 1.51 | 12.57 ± 1.44 | 13.03 ± 1.30 |
| First | Islands 448 | 448 | 1248 | 448 / 448 / 448 / 448 | 8.27 ± 0.55 | 8.90 ± 0.66 | 8.29 ± 0.53 | 8.23 ± 0.58 | 8.20 ± 0.68 | 8.76 ± 0.66 |
| First | Balanced | 1022 | 1536 | 512 / 512 / 512 / 512 | 8.42 ± 0.54 | 9.20 ± 0.77 | 8.30 ± 0.60 | 8.32 ± 0.65 | 8.29 ± 0.75 | 8.59 ± 0.75 |
| Second | Pure slalom | 0 | 2048 | 0 / 256 / 256 / 256 | 14.66 ± 1.92 | 13.75 ± 2.36 | 13.37 ± 1.20 | 13.36 ± 1.43 | 13.42 ± 1.36 | 13.25 ± 1.16 |
| Second | Half forks | 0 | 1024 | 0 / 256 / 256 / 256 | 9.11 ± 0.67 | 10.03 ± 0.27 | 10.04 ± 0.34 | 10.03 ± 0.32 | 10.02 ± 0.33 | 9.91 ± 0.31 |
| Second | Low 64 | 64 | 1792 | 64 / 256 / 256 / 256 | 13.61 ± 1.29 | 11.60 ± 1.62 | 11.91 ± 1.58 | 11.61 ± 1.25 | 11.70 ± 1.48 | 12.35 ± 1.23 |
| Second | Low 192 | 189 | 576 | 128 / 128 / 128 / 128 | 7.01 ± 1.59 | 8.05 ± 1.28 | 7.04 ± 1.79 | 7.11 ± 1.73 | 6.87 ± 1.45 | 7.37 ± 1.50 |
| Second | Edge 255 | 255 | 1791 | 192 / 256 / 256 / 256 | 12.15 ± 1.41 | 11.73 ± 1.55 | 11.84 ± 1.56 | 11.76 ± 1.50 | 11.78 ± 1.43 | 12.36 ± 1.21 |
| Second | Edge 256 | 256 | 1792 | 256 / 256 / 256 / 256 | 11.84 ± 1.22 | 11.97 ± 1.23 | 11.96 ± 1.16 | 11.96 ± 1.42 | 11.84 ± 1.36 | 12.30 ± 0.85 |
| Second | Islands 448 | 447 | 1248 | 384 / 384 / 384 / 384 | 8.48 ± 1.61 | 8.93 ± 1.43 | 8.57 ± 1.73 | 8.31 ± 1.30 | 8.48 ± 1.42 | 8.75 ± 1.14 |
| Second | Balanced | 1020 | 1536 | 512 / 512 / 512 / 512 | 8.60 ± 0.91 | 9.16 ± 1.13 | 8.50 ± 0.98 | 8.52 ± 1.13 | 8.57 ± 0.98 | 8.79 ± 1.39 |

## All references

Main has 192 pairs and transfer has 128. Positive savings indicate less time. Wins are strict. Saved ≥10% includes the boundary. Within 10% allows a slowdown up to and including 10%. Worst is the largest relative difference in caller time, positive for slower. Faster control and faster repeat take the lower time separately for each fit, session and batch.

| Group | Rule | Reference | Rule ms | Ref ms | Saved | Wins | Saved ≥10% | Within 10% | Worst |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | Order8 | Faster control | 8.597 | 8.259 | -4.09% | 51 | 1 | 163 | +28.11% |
| Main | Order8 | Faster repeat | 8.597 | 8.276 | -3.87% | 53 | 1 | 172 | +20.33% |
| Main | Order8 | Flex8 | 8.597 | 8.629 | +0.38% | 101 | 5 | 185 | +21.64% |
| Main | Order8 | Fixed256 | 8.597 | 8.747 | +1.72% | 91 | 42 | 169 | +28.11% |
| Main | Order8 | CPU8 | 8.597 | 9.695 | +11.33% | 186 | 101 | 192 | +9.57% |
| Main | Order8 | Metal | 8.597 | 61.647 | +86.06% | 192 | 192 | 192 | -66.74% |
| Main | Order8 | Early8 | 8.597 | 8.542 | -0.64% | 83 | 11 | 183 | +17.86% |
| Main | Order8 | Step8 | 8.597 | 8.335 | -3.14% | 47 | 1 | 185 | +17.03% |
| Main | Order8 | Switch8 | 8.597 | 8.873 | +3.12% | 154 | 2 | 192 | +7.83% |
| Main | Early8 | Faster control | 8.542 | 8.259 | -3.43% | 54 | 2 | 167 | +21.44% |
| Main | Early8 | Faster repeat | 8.542 | 8.276 | -3.22% | 60 | 1 | 157 | +18.70% |
| Main | Early8 | Flex8 | 8.542 | 8.629 | +1.01% | 117 | 12 | 174 | +19.07% |
| Main | Early8 | Fixed256 | 8.542 | 8.747 | +2.34% | 90 | 30 | 185 | +21.44% |
| Main | Early8 | CPU8 | 8.542 | 9.695 | +11.89% | 172 | 112 | 191 | +10.64% |
| Main | Early8 | Metal | 8.542 | 61.647 | +86.14% | 192 | 192 | 192 | -66.02% |
| Main | Early8 | Order8 | 8.542 | 8.597 | +0.63% | 109 | 7 | 179 | +19.66% |
| Main | Early8 | Step8 | 8.542 | 8.335 | -2.48% | 74 | 1 | 169 | +26.74% |
| Main | Early8 | Switch8 | 8.542 | 8.873 | +3.73% | 141 | 27 | 190 | +13.21% |
| Main | Step8 | Faster control | 8.335 | 8.259 | -0.92% | 82 | 3 | 181 | +18.60% |
| Main | Step8 | Faster repeat | 8.335 | 8.276 | -0.72% | 85 | 2 | 180 | +19.13% |
| Main | Step8 | Flex8 | 8.335 | 8.629 | +3.40% | 148 | 9 | 187 | +18.60% |
| Main | Step8 | Fixed256 | 8.335 | 8.747 | +4.71% | 107 | 57 | 186 | +17.74% |
| Main | Step8 | CPU8 | 8.335 | 9.695 | +14.02% | 188 | 147 | 191 | +10.45% |
| Main | Step8 | Metal | 8.335 | 61.647 | +86.48% | 192 | 192 | 192 | -68.16% |
| Main | Step8 | Order8 | 8.335 | 8.597 | +3.04% | 145 | 5 | 191 | +30.77% |
| Main | Step8 | Early8 | 8.335 | 8.542 | +2.42% | 118 | 23 | 189 | +25.28% |
| Main | Step8 | Switch8 | 8.335 | 8.873 | +6.06% | 168 | 47 | 191 | +20.93% |
| Main | Switch8 | Faster control | 8.873 | 8.259 | -7.44% | 15 | 0 | 135 | +31.53% |
| Main | Switch8 | Faster repeat | 8.873 | 8.276 | -7.22% | 19 | 0 | 129 | +24.65% |
| Main | Switch8 | Flex8 | 8.873 | 8.629 | -2.83% | 39 | 0 | 184 | +17.90% |
| Main | Switch8 | Fixed256 | 8.873 | 8.747 | -1.44% | 79 | 23 | 140 | +31.53% |
| Main | Switch8 | CPU8 | 8.873 | 9.695 | +8.47% | 174 | 70 | 192 | +9.21% |
| Main | Switch8 | Metal | 8.873 | 61.647 | +85.61% | 192 | 192 | 192 | -67.30% |
| Main | Switch8 | Order8 | 8.873 | 8.597 | -3.22% | 38 | 0 | 189 | +18.83% |
| Main | Switch8 | Early8 | 8.873 | 8.542 | -3.88% | 51 | 2 | 157 | +24.72% |
| Main | Switch8 | Step8 | 8.873 | 8.335 | -6.45% | 24 | 1 | 129 | +25.49% |
| Transfer | Order8 | Faster control | 10.503 | 10.397 | -1.01% | 55 | 1 | 121 | +21.80% |
| Transfer | Order8 | Faster repeat | 10.503 | 10.369 | -1.29% | 51 | 0 | 119 | +23.64% |
| Transfer | Order8 | Flex8 | 10.503 | 10.824 | +2.97% | 84 | 14 | 122 | +19.40% |
| Transfer | Order8 | Fixed256 | 10.503 | 10.833 | +3.05% | 80 | 22 | 127 | +21.80% |
| Transfer | Order8 | CPU8 | 10.503 | 12.157 | +13.61% | 119 | 95 | 123 | +16.24% |
| Transfer | Order8 | Metal | 10.503 | 64.839 | +83.80% | 128 | 128 | 128 | -67.86% |
| Transfer | Order8 | Early8 | 10.503 | 10.474 | -0.27% | 58 | 1 | 125 | +16.21% |
| Transfer | Order8 | Step8 | 10.503 | 10.451 | -0.50% | 59 | 0 | 126 | +12.64% |
| Transfer | Order8 | Switch8 | 10.503 | 10.765 | +2.43% | 88 | 3 | 127 | +15.89% |
| Transfer | Early8 | Faster control | 10.474 | 10.397 | -0.74% | 64 | 1 | 121 | +19.42% |
| Transfer | Early8 | Faster repeat | 10.474 | 10.369 | -1.01% | 66 | 0 | 119 | +21.01% |
| Transfer | Early8 | Flex8 | 10.474 | 10.824 | +3.23% | 86 | 18 | 122 | +19.42% |
| Transfer | Early8 | Fixed256 | 10.474 | 10.833 | +3.31% | 85 | 19 | 127 | +19.20% |
| Transfer | Early8 | CPU8 | 10.474 | 12.157 | +13.85% | 119 | 94 | 123 | +16.26% |
| Transfer | Early8 | Metal | 10.474 | 64.839 | +83.85% | 128 | 128 | 128 | -66.61% |
| Transfer | Early8 | Order8 | 10.474 | 10.503 | +0.27% | 70 | 3 | 127 | +19.21% |
| Transfer | Early8 | Step8 | 10.474 | 10.451 | -0.22% | 64 | 0 | 128 | +9.88% |
| Transfer | Early8 | Switch8 | 10.474 | 10.765 | +2.70% | 93 | 1 | 128 | +6.99% |
| Transfer | Step8 | Faster control | 10.451 | 10.397 | -0.51% | 57 | 1 | 122 | +19.31% |
| Transfer | Step8 | Faster repeat | 10.451 | 10.369 | -0.79% | 59 | 0 | 120 | +19.72% |
| Transfer | Step8 | Flex8 | 10.451 | 10.824 | +3.45% | 84 | 19 | 122 | +19.31% |
| Transfer | Step8 | Fixed256 | 10.451 | 10.833 | +3.53% | 80 | 21 | 128 | +8.48% |
| Transfer | Step8 | CPU8 | 10.451 | 12.157 | +14.04% | 118 | 101 | 123 | +16.15% |
| Transfer | Step8 | Metal | 10.451 | 64.839 | +83.88% | 128 | 128 | 128 | -68.19% |
| Transfer | Step8 | Order8 | 10.451 | 10.503 | +0.50% | 69 | 2 | 128 | +9.87% |
| Transfer | Step8 | Early8 | 10.451 | 10.474 | +0.22% | 64 | 0 | 128 | +7.80% |
| Transfer | Step8 | Switch8 | 10.451 | 10.765 | +2.92% | 92 | 3 | 128 | +5.65% |
| Transfer | Switch8 | Faster control | 10.765 | 10.397 | -3.53% | 28 | 1 | 111 | +19.64% |
| Transfer | Switch8 | Faster repeat | 10.765 | 10.369 | -3.82% | 25 | 0 | 115 | +21.45% |
| Transfer | Switch8 | Flex8 | 10.765 | 10.824 | +0.55% | 52 | 10 | 117 | +17.87% |
| Transfer | Switch8 | Fixed256 | 10.765 | 10.833 | +0.63% | 71 | 16 | 121 | +19.64% |
| Transfer | Switch8 | CPU8 | 10.765 | 12.157 | +11.46% | 119 | 68 | 123 | +14.75% |
| Transfer | Switch8 | Metal | 10.765 | 64.839 | +83.40% | 128 | 128 | 128 | -65.84% |
| Transfer | Switch8 | Order8 | 10.765 | 10.503 | -2.49% | 40 | 1 | 122 | +13.68% |
| Transfer | Switch8 | Early8 | 10.765 | 10.474 | -2.78% | 35 | 0 | 125 | +12.94% |
| Transfer | Switch8 | Step8 | 10.765 | 10.451 | -3.01% | 36 | 0 | 120 | +12.06% |

## Every breach

Each row exceeded 110% of the faster original control time. The two GPU counts show the number of small cases on Metal. A negative final value means the live rule was faster than both repeats. Repeats do not alter a verdict.

| Group | Session | Rule | Batch | Fit | Rule GPU | Winner | Winner GPU | Overhead | vs best repeat |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | Order8 | S831 | 110202 | 128 | Fixed256 | 256 | 22.51% | +17.15% |
| Main | First | Order8 | S704 | 110203 | 128 | Fixed256 | 256 | 13.92% | +18.17% |
| Main | First | Order8 | S864 | 110203 | 128 | Fixed256 | 256 | 22.40% | +20.33% |
| Main | First | Order8 | S512 | 110204 | 128 | Fixed256 | 256 | 20.35% | +4.59% |
| Main | First | Order8 | S832 | 110204 | 128 | Fixed256 | 256 | 10.32% | +11.33% |
| Main | First | Order8 | S895 | 110204 | 128 | Fixed256 | 256 | 10.46% | +7.04% |
| Main | First | Order8 | S768 | 110205 | 128 | Fixed256 | 256 | 14.39% | +6.67% |
| Main | First | Order8 | S864 | 110205 | 128 | Fixed256 | 256 | 12.39% | +9.51% |
| Main | First | Order8 | S864 | 110206 | 128 | Fixed256 | 256 | 14.46% | +8.49% |
| Main | First | Order8 | S832 | 110207 | 128 | Fixed256 | 256 | 11.19% | +3.72% |
| Main | First | Order8 | S704 | 110208 | 128 | Fixed256 | 256 | 13.75% | +18.15% |
| Main | First | Order8 | S832 | 110208 | 128 | Fixed256 | 256 | 15.38% | +6.40% |
| Main | First | Order8 | S833 | 110208 | 64 | Fixed256 | 256 | 15.22% | +16.40% |
| Main | First | Early8 | S833 | 110201 | 256 | Flex8 | 64 | 10.61% | +7.71% |
| Main | First | Early8 | S831 | 110202 | 128 | Fixed256 | 256 | 18.14% | +12.97% |
| Main | First | Early8 | S833 | 110202 | 256 | Flex8 | 64 | 11.53% | +12.54% |
| Main | First | Early8 | S512 | 110204 | 128 | Fixed256 | 256 | 17.22% | +1.87% |
| Main | First | Early8 | S768 | 110205 | 128 | Fixed256 | 256 | 16.69% | +8.81% |
| Main | First | Step8 | S512 | 110204 | 128 | Fixed256 | 256 | 15.31% | +0.22% |
| Main | First | Step8 | S704 | 110208 | 128 | Fixed256 | 256 | 11.40% | +15.71% |
| Main | First | Step8 | S832 | 110208 | 192 | Fixed256 | 256 | 17.74% | +8.58% |
| Main | First | Switch8 | S831 | 110201 | 128 | Fixed256 | 256 | 10.73% | +10.03% |
| Main | First | Switch8 | S895 | 110201 | 128 | Fixed256 | 256 | 12.91% | +12.85% |
| Main | First | Switch8 | S768 | 110202 | 128 | Fixed256 | 256 | 16.48% | +17.04% |
| Main | First | Switch8 | S831 | 110202 | 128 | Fixed256 | 256 | 16.91% | +11.79% |
| Main | First | Switch8 | S832 | 110202 | 128 | Fixed256 | 256 | 10.99% | +13.36% |
| Main | First | Switch8 | S864 | 110202 | 128 | Fixed256 | 256 | 13.11% | +12.29% |
| Main | First | Switch8 | S895 | 110202 | 128 | Fixed256 | 256 | 14.51% | +14.78% |
| Main | First | Switch8 | S704 | 110203 | 128 | Fixed256 | 256 | 11.36% | +15.51% |
| Main | First | Switch8 | S800 | 110203 | 128 | Fixed256 | 256 | 12.46% | +13.86% |
| Main | First | Switch8 | S832 | 110203 | 128 | Fixed256 | 256 | 13.45% | +6.01% |
| Main | First | Switch8 | S833 | 110203 | 64 | Fixed256 | 256 | 14.67% | +14.77% |
| Main | First | Switch8 | S864 | 110203 | 128 | Fixed256 | 256 | 22.54% | +20.46% |
| Main | First | Switch8 | S895 | 110203 | 128 | Fixed256 | 256 | 16.65% | +14.85% |
| Main | First | Switch8 | S512 | 110204 | 128 | Fixed256 | 256 | 16.06% | +0.86% |
| Main | First | Switch8 | S768 | 110204 | 128 | Fixed256 | 256 | 15.17% | +12.99% |
| Main | First | Switch8 | S831 | 110204 | 128 | Fixed256 | 256 | 13.13% | +14.91% |
| Main | First | Switch8 | S832 | 110204 | 128 | Fixed256 | 256 | 13.36% | +14.40% |
| Main | First | Switch8 | S895 | 110204 | 128 | Fixed256 | 256 | 19.28% | +15.59% |
| Main | First | Switch8 | S768 | 110205 | 128 | Fixed256 | 256 | 16.25% | +8.41% |
| Main | First | Switch8 | S800 | 110205 | 128 | Fixed256 | 256 | 12.24% | +17.58% |
| Main | First | Switch8 | S831 | 110205 | 128 | Fixed256 | 256 | 17.39% | +16.43% |
| Main | First | Switch8 | S832 | 110205 | 128 | Fixed256 | 256 | 11.05% | +10.53% |
| Main | First | Switch8 | S864 | 110205 | 128 | Fixed256 | 256 | 15.63% | +12.67% |
| Main | First | Switch8 | S895 | 110205 | 128 | Fixed256 | 256 | 18.03% | +20.60% |
| Main | First | Switch8 | S800 | 110206 | 128 | Fixed256 | 256 | 13.20% | +11.71% |
| Main | First | Switch8 | S832 | 110206 | 128 | Fixed256 | 256 | 12.71% | +14.40% |
| Main | First | Switch8 | S864 | 110206 | 128 | Fixed256 | 256 | 16.02% | +9.97% |
| Main | First | Switch8 | S895 | 110206 | 128 | Fixed256 | 256 | 12.27% | +14.19% |
| Main | First | Switch8 | S831 | 110207 | 128 | Fixed256 | 256 | 10.90% | +9.69% |
| Main | First | Switch8 | S832 | 110207 | 128 | Fixed256 | 256 | 13.84% | +6.20% |
| Main | First | Switch8 | S833 | 110207 | 64 | Fixed256 | 256 | 11.93% | +11.83% |
| Main | First | Switch8 | S864 | 110207 | 128 | Fixed256 | 256 | 14.22% | +12.37% |
| Main | First | Switch8 | S895 | 110207 | 128 | Fixed256 | 256 | 14.97% | +17.82% |
| Main | First | Switch8 | S768 | 110208 | 128 | Fixed256 | 256 | 10.46% | +11.05% |
| Main | First | Switch8 | S800 | 110208 | 128 | Fixed256 | 256 | 15.05% | +12.98% |
| Main | First | Switch8 | S831 | 110208 | 128 | Fixed256 | 256 | 14.25% | +18.43% |
| Main | First | Switch8 | S832 | 110208 | 128 | Fixed256 | 256 | 21.03% | +11.61% |
| Main | First | Switch8 | S833 | 110208 | 64 | Fixed256 | 256 | 11.57% | +12.72% |
| Main | First | Switch8 | S864 | 110208 | 128 | Fixed256 | 256 | 13.50% | +16.35% |
| Main | First | Switch8 | S895 | 110208 | 128 | Fixed256 | 256 | 11.50% | +10.81% |
| Main | Second | Order8 | S896 | 110201 | 256 | Flex8 | 64 | 13.54% | +12.86% |
| Main | Second | Order8 | S896 | 110203 | 256 | Flex8 | 64 | 16.39% | +15.87% |
| Main | Second | Order8 | S832 | 110204 | 128 | Fixed256 | 256 | 13.75% | +8.50% |
| Main | Second | Order8 | S896 | 110204 | 256 | Flex8 | 64 | 11.71% | +12.84% |
| Main | Second | Order8 | S800 | 110205 | 64 | Fixed256 | 256 | 10.69% | +4.90% |
| Main | Second | Order8 | S896 | 110205 | 256 | Flex8 | 64 | 17.66% | +14.88% |
| Main | Second | Order8 | S512 | 110206 | 128 | Fixed256 | 256 | 13.43% | +14.96% |
| Main | Second | Order8 | S704 | 110206 | 128 | Fixed256 | 256 | 10.49% | +18.22% |
| Main | Second | Order8 | S800 | 110206 | 64 | Flex8 | 64 | 16.96% | +9.94% |
| Main | Second | Order8 | S831 | 110206 | 128 | Fixed256 | 256 | 28.11% | +17.19% |
| Main | Second | Order8 | S832 | 110206 | 128 | Fixed256 | 256 | 11.01% | +8.67% |
| Main | Second | Order8 | S896 | 110206 | 256 | Flex8 | 64 | 13.72% | +16.28% |
| Main | Second | Order8 | S831 | 110207 | 128 | Fixed256 | 256 | 11.26% | +9.93% |
| Main | Second | Order8 | S832 | 110207 | 128 | Fixed256 | 256 | 13.03% | +14.26% |
| Main | Second | Order8 | S800 | 110208 | 64 | Fixed256 | 256 | 10.95% | +9.89% |
| Main | Second | Order8 | S832 | 110208 | 128 | Fixed256 | 256 | 12.71% | +5.11% |
| Main | Second | Early8 | S833 | 110201 | 256 | Flex8 | 64 | 11.69% | +11.48% |
| Main | Second | Early8 | S864 | 110201 | 256 | Flex8 | 64 | 15.95% | +17.84% |
| Main | Second | Early8 | S896 | 110201 | 256 | Flex8 | 64 | 14.35% | +13.67% |
| Main | Second | Early8 | S833 | 110203 | 256 | Flex8 | 64 | 11.30% | +11.20% |
| Main | Second | Early8 | S864 | 110203 | 256 | Flex8 | 64 | 15.60% | +14.80% |
| Main | Second | Early8 | S895 | 110203 | 256 | Flex8 | 64 | 10.23% | +10.49% |
| Main | Second | Early8 | S896 | 110203 | 256 | Flex8 | 64 | 16.65% | +16.13% |
| Main | Second | Early8 | S864 | 110204 | 256 | Flex8 | 64 | 11.92% | +11.53% |
| Main | Second | Early8 | S896 | 110204 | 256 | Flex8 | 64 | 11.30% | +12.43% |
| Main | Second | Early8 | S800 | 110205 | 64 | Fixed256 | 256 | 21.44% | +15.09% |
| Main | Second | Early8 | S833 | 110205 | 256 | Flex8 | 64 | 15.18% | +15.35% |
| Main | Second | Early8 | S864 | 110205 | 256 | Flex8 | 64 | 19.07% | +18.70% |
| Main | Second | Early8 | S896 | 110205 | 256 | Flex8 | 64 | 18.81% | +16.00% |
| Main | Second | Early8 | S831 | 110206 | 128 | Fixed256 | 256 | 14.12% | +4.39% |
| Main | Second | Early8 | S864 | 110206 | 256 | Flex8 | 64 | 14.78% | +15.44% |
| Main | Second | Early8 | S896 | 110206 | 256 | Flex8 | 64 | 12.86% | +15.40% |
| Main | Second | Early8 | S831 | 110207 | 128 | Fixed256 | 256 | 12.58% | +11.23% |
| Main | Second | Early8 | S833 | 110207 | 256 | Flex8 | 64 | 14.66% | +14.19% |
| Main | Second | Early8 | S800 | 110208 | 64 | Fixed256 | 256 | 12.57% | +11.49% |
| Main | Second | Early8 | S833 | 110208 | 256 | Flex8 | 64 | 13.77% | +14.13% |
| Main | Second | Step8 | S896 | 110201 | 256 | Flex8 | 64 | 13.56% | +12.88% |
| Main | Second | Step8 | S896 | 110203 | 256 | Flex8 | 64 | 16.83% | +16.31% |
| Main | Second | Step8 | S896 | 110204 | 256 | Flex8 | 64 | 10.72% | +11.85% |
| Main | Second | Step8 | S896 | 110205 | 256 | Flex8 | 64 | 18.60% | +15.80% |
| Main | Second | Step8 | S512 | 110206 | 128 | Fixed256 | 256 | 12.26% | +13.77% |
| Main | Second | Step8 | S831 | 110206 | 192 | Fixed256 | 256 | 13.01% | +3.38% |
| Main | Second | Step8 | S896 | 110206 | 256 | Flex8 | 64 | 12.83% | +15.37% |
| Main | Second | Step8 | S831 | 110207 | 192 | Fixed256 | 256 | 16.50% | +15.10% |
| Main | Second | Switch8 | S831 | 110201 | 128 | Fixed256 | 256 | 10.29% | +7.57% |
| Main | Second | Switch8 | S832 | 110201 | 128 | Fixed256 | 256 | 11.73% | +13.40% |
| Main | Second | Switch8 | S896 | 110201 | 256 | Flex8 | 64 | 11.63% | +10.97% |
| Main | Second | Switch8 | S832 | 110203 | 128 | Fixed256 | 256 | 10.75% | +10.01% |
| Main | Second | Switch8 | S896 | 110203 | 256 | Flex8 | 64 | 14.73% | +14.22% |
| Main | Second | Switch8 | S831 | 110204 | 128 | Fixed256 | 256 | 12.51% | +10.96% |
| Main | Second | Switch8 | S832 | 110204 | 128 | Fixed256 | 256 | 19.26% | +13.75% |
| Main | Second | Switch8 | S800 | 110205 | 64 | Fixed256 | 256 | 31.53% | +24.65% |
| Main | Second | Switch8 | S831 | 110205 | 128 | Fixed256 | 256 | 11.20% | +8.32% |
| Main | Second | Switch8 | S896 | 110205 | 256 | Flex8 | 64 | 17.28% | +14.51% |
| Main | Second | Switch8 | S831 | 110206 | 128 | Fixed256 | 256 | 20.08% | +9.85% |
| Main | Second | Switch8 | S832 | 110206 | 128 | Fixed256 | 256 | 16.96% | +14.49% |
| Main | Second | Switch8 | S896 | 110206 | 256 | Flex8 | 64 | 13.10% | +15.65% |
| Main | Second | Switch8 | S800 | 110207 | 64 | Flex8 | 64 | 10.50% | +10.22% |
| Main | Second | Switch8 | S832 | 110207 | 128 | Fixed256 | 256 | 13.10% | +14.34% |
| Main | Second | Switch8 | S831 | 110208 | 128 | Fixed256 | 256 | 10.74% | +5.29% |
| Main | Second | Switch8 | S832 | 110208 | 128 | Fixed256 | 256 | 17.06% | +9.16% |
| Transfer | First | Order8 | Half forks | 110201 | 256 | Flex8 | 0 | 16.59% | +15.46% |
| Transfer | First | Order8 | Half forks | 110205 | 256 | Flex8 | 0 | 13.83% | +13.12% |
| Transfer | First | Early8 | Half forks | 110201 | 256 | Flex8 | 0 | 18.73% | +17.57% |
| Transfer | First | Early8 | Half forks | 110205 | 256 | Flex8 | 0 | 11.46% | +10.76% |
| Transfer | First | Step8 | Half forks | 110201 | 256 | Flex8 | 0 | 17.59% | +16.44% |
| Transfer | First | Step8 | Half forks | 110205 | 256 | Flex8 | 0 | 12.08% | +11.38% |
| Transfer | First | Switch8 | Half forks | 110201 | 256 | Flex8 | 0 | 16.17% | +15.04% |
| Transfer | First | Switch8 | Edge 256 | 110204 | 256 | Flex8 | 256 | 10.43% | +9.04% |
| Transfer | First | Switch8 | Half forks | 110205 | 256 | Flex8 | 0 | 11.42% | +10.72% |
| Transfer | Second | Order8 | Half forks | 110201 | 256 | Flex8 | 0 | 15.85% | +12.09% |
| Transfer | Second | Order8 | Half forks | 110203 | 256 | Flex8 | 0 | 17.10% | +16.84% |
| Transfer | Second | Order8 | Half forks | 110205 | 256 | Flex8 | 0 | 19.40% | +19.81% |
| Transfer | Second | Order8 | Low 192 | 110205 | 128 | Fixed256 | 256 | 21.80% | +23.64% |
| Transfer | Second | Order8 | Half forks | 110206 | 256 | Flex8 | 0 | 18.92% | +19.41% |
| Transfer | Second | Early8 | Half forks | 110201 | 256 | Flex8 | 0 | 15.22% | +11.48% |
| Transfer | Second | Early8 | Half forks | 110203 | 256 | Flex8 | 0 | 18.46% | +18.20% |
| Transfer | Second | Early8 | Half forks | 110205 | 256 | Flex8 | 0 | 19.42% | +19.83% |
| Transfer | Second | Early8 | Low 192 | 110205 | 128 | Fixed256 | 256 | 19.20% | +21.01% |
| Transfer | Second | Early8 | Half forks | 110206 | 256 | Flex8 | 0 | 18.81% | +19.30% |
| Transfer | Second | Step8 | Half forks | 110201 | 256 | Flex8 | 0 | 15.85% | +12.10% |
| Transfer | Second | Step8 | Half forks | 110203 | 256 | Flex8 | 0 | 18.07% | +17.81% |
| Transfer | Second | Step8 | Half forks | 110205 | 256 | Flex8 | 0 | 19.31% | +19.72% |
| Transfer | Second | Step8 | Half forks | 110206 | 256 | Flex8 | 0 | 17.91% | +18.39% |
| Transfer | Second | Switch8 | Half forks | 110201 | 256 | Flex8 | 0 | 13.05% | +9.39% |
| Transfer | Second | Switch8 | Edge 255 | 110202 | 256 | Fixed256 | 256 | 10.84% | +10.48% |
| Transfer | Second | Switch8 | Low 192 | 110202 | 128 | Flex8 | 128 | 10.02% | +7.35% |
| Transfer | Second | Switch8 | Half forks | 110203 | 256 | Flex8 | 0 | 16.86% | +16.60% |
| Transfer | Second | Switch8 | Low 192 | 110203 | 128 | Flex8 | 128 | 10.06% | +8.39% |
| Transfer | Second | Switch8 | Edge 256 | 110204 | 256 | Fixed256 | 256 | 12.11% | +11.12% |
| Transfer | Second | Switch8 | Half forks | 110205 | 256 | Flex8 | 0 | 17.87% | +18.28% |
| Transfer | Second | Switch8 | Low 192 | 110205 | 128 | Fixed256 | 256 | 19.64% | +21.45% |
| Transfer | Second | Switch8 | Low 64 | 110205 | 256 | Fixed256 | 256 | 14.79% | +9.45% |
| Transfer | Second | Switch8 | Balanced | 110206 | 512 | Flex8 | 512 | 12.17% | +19.03% |
| Transfer | Second | Switch8 | Half forks | 110206 | 256 | Flex8 | 0 | 17.67% | +18.15% |
| Transfer | Second | Switch8 | Low 64 | 110207 | 256 | Fixed256 | 256 | 10.26% | +5.91% |
| Transfer | Second | Switch8 | Edge 255 | 110208 | 256 | Fixed256 | 256 | 10.07% | +7.89% |
| Transfer | Second | Switch8 | Low 64 | 110208 | 256 | Fixed256 | 256 | 11.54% | +4.50% |
