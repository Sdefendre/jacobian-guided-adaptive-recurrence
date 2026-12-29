# D3.3 · Batch measurements and latency misses

[Findings](README.md) · [Protocol](protocol.md) · [Interactive report](results.html) · [Summary JSON](summary.json)

Values are milliseconds per request. Each batch mean covers eight fitted models using the same grids. Every fitted model contributes the median of ten full calls. Positive savings mean lower time. Extra batch names end in the slot number within that group.

## Main

### Effect of allocating 192 earlier

Q and L count small grids scoring at most five and 15 respectively. GPU quotas are Flex8, StepAxes and EarlyAxes. Savings and wins compare EarlyAxes with StepAxes. Inside counts StepAxes and EarlyAxes pairs within 10% of the faster control, out of eight each.

| Session | Batch | Q | L | GPU quotas | Flex8 | FixedAxes | StepAxes | EarlyAxes | Saved | Wins | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S128 | 128 | 256 | 128 / 128 / 128 | 6.451 | 8.583 | 6.600 | 6.556 | +0.66% | 4 | 6 / 7 |
| First | S512 | 128 | 640 | 128 / 128 / 128 | 9.961 | 9.350 | 9.618 | 9.668 | -0.52% | 2 | 7 / 6 |
| First | S704 | 127 | 832 | 64 / 64 / 192 | 10.994 | 9.914 | 10.993 | 10.091 | +8.20% | 8 | 5 / 7 |
| First | S768 | 128 | 896 | 128 / 192 / 192 | 10.621 | 9.919 | 10.297 | 10.242 | +0.54% | 5 | 8 / 8 |
| First | S831 | 127 | 959 | 64 / 192 / 192 | 11.737 | 10.655 | 11.235 | 11.111 | +1.11% | 6 | 7 / 6 |
| First | S832 | 128 | 960 | 128 / 192 / 192 | 11.875 | 11.054 | 11.267 | 11.576 | -2.74% | 3 | 6 / 7 |
| First | S864 | 127 | 992 | 64 / 192 / 192 | 11.972 | 10.898 | 11.429 | 11.536 | -0.94% | 4 | 7 / 7 |
| First | S895 | 128 | 1023 | 128 / 192 / 192 | 11.357 | 10.752 | 11.278 | 10.936 | +3.03% | 5 | 6 / 8 |
| First | S896 | 128 | 1024 | 128 / 256 / 256 | 11.312 | 10.737 | 10.733 | 10.614 | +1.11% | 5 | 8 / 8 |
| First | S897 | 127 | 1025 | 64 / 256 / 256 | 13.013 | 11.952 | 12.183 | 11.914 | +2.21% | 5 | 7 / 7 |
| First | S960 | 128 | 1088 | 128 / 256 / 256 | 11.994 | 11.387 | 11.544 | 11.802 | -2.24% | 2 | 7 / 6 |
| First | S1792 | 128 | 1920 | 128 / 256 / 256 | 17.733 | 17.427 | 16.960 | 17.061 | -0.59% | 3 | 8 / 8 |
| Second | S128 | 128 | 256 | 128 / 128 / 128 | 5.453 | 7.938 | 5.464 | 5.497 | -0.59% | 3 | 7 / 7 |
| Second | S512 | 128 | 640 | 128 / 128 / 128 | 7.598 | 7.624 | 7.652 | 7.607 | +0.59% | 4 | 8 / 8 |
| Second | S704 | 127 | 832 | 64 / 64 / 192 | 8.956 | 8.183 | 9.032 | 8.430 | +6.66% | 8 | 4 / 8 |
| Second | S768 | 128 | 896 | 128 / 192 / 192 | 9.116 | 8.378 | 8.663 | 8.962 | -3.45% | 2 | 7 / 7 |
| Second | S831 | 128 | 959 | 128 / 192 / 192 | 9.373 | 8.622 | 9.008 | 8.902 | +1.18% | 5 | 7 / 8 |
| Second | S832 | 128 | 960 | 128 / 192 / 192 | 9.457 | 8.566 | 8.914 | 9.073 | -1.79% | 3 | 8 / 8 |
| Second | S864 | 126 | 992 | 64 / 192 / 192 | 9.910 | 9.577 | 9.055 | 9.143 | -0.97% | 3 | 8 / 8 |
| Second | S895 | 128 | 1023 | 128 / 192 / 192 | 9.562 | 8.695 | 9.277 | 9.145 | +1.42% | 6 | 6 / 8 |
| Second | S896 | 128 | 1024 | 128 / 256 / 256 | 10.062 | 9.047 | 9.215 | 9.244 | -0.32% | 4 | 8 / 8 |
| Second | S897 | 127 | 1025 | 64 / 256 / 256 | 10.021 | 9.097 | 9.040 | 9.119 | -0.88% | 2 | 8 / 8 |
| Second | S960 | 128 | 1088 | 128 / 256 / 256 | 10.430 | 9.667 | 9.557 | 9.611 | -0.57% | 3 | 8 / 8 |
| Second | S1792 | 127 | 1920 | 64 / 256 / 256 | 15.261 | 14.305 | 14.415 | 14.352 | +0.44% | 5 | 8 / 8 |

### Effect of GPU ordering at 256

Moved counts positions where the order changes. Each comparison fixes the members, the CPU order and solver work. Savings compare Axes with stable order separately for the original and repeated calls. GPU command duration overlaps CPU work.

| Session | Batch | Moved | Caller saved | Repeat saved | GPU saved | GPU repeat saved | Stable | Axes | Stable repeat | Axes repeat | GPU stable | GPU Axes | GPU stable repeat | GPU Axes repeat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S128 | 0 | +3.87% | +0.21% | +2.10% | +2.18% | 8.929 | 8.583 | 8.498 | 8.480 | 6.302 | 6.170 | 6.040 | 5.908 |
| First | S512 | 0 | +0.92% | +7.69% | -2.70% | +5.07% | 9.437 | 9.350 | 9.509 | 8.778 | 5.788 | 5.944 | 6.059 | 5.752 |
| First | S704 | 8 | +4.98% | +3.26% | +18.06% | +18.43% | 10.433 | 9.914 | 10.286 | 9.951 | 7.322 | 6.000 | 7.372 | 6.013 |
| First | S768 | 0 | -2.37% | -0.40% | +1.38% | -0.46% | 9.689 | 9.919 | 9.833 | 9.872 | 6.125 | 6.040 | 5.938 | 5.965 |
| First | S831 | 7 | +1.51% | +5.90% | +21.94% | +26.63% | 10.819 | 10.655 | 11.196 | 10.536 | 7.814 | 6.099 | 8.188 | 6.007 |
| First | S832 | 0 | -2.50% | -0.91% | -0.72% | -4.42% | 10.785 | 11.054 | 10.954 | 11.054 | 6.171 | 6.215 | 5.844 | 6.103 |
| First | S864 | 4 | +0.46% | +4.01% | +21.14% | +24.84% | 10.948 | 10.898 | 10.983 | 10.542 | 7.500 | 5.914 | 7.560 | 5.682 |
| First | S895 | 0 | -0.07% | -0.11% | +0.15% | +0.84% | 10.744 | 10.752 | 10.635 | 10.646 | 5.549 | 5.540 | 5.595 | 5.548 |
| First | S896 | 0 | +0.45% | -2.95% | +3.15% | +2.98% | 10.786 | 10.737 | 10.471 | 10.780 | 5.841 | 5.657 | 5.758 | 5.587 |
| First | S897 | 0 | +1.52% | -3.55% | -0.24% | +2.30% | 12.136 | 11.952 | 11.759 | 12.177 | 7.522 | 7.540 | 7.654 | 7.479 |
| First | S960 | 0 | -0.40% | +0.97% | -4.52% | -3.12% | 11.342 | 11.387 | 11.251 | 11.142 | 5.835 | 6.099 | 5.824 | 6.006 |
| First | S1792 | 0 | -5.28% | -0.78% | -3.97% | +4.22% | 16.553 | 17.427 | 16.667 | 16.798 | 5.714 | 5.941 | 5.930 | 5.680 |
| Second | S128 | 0 | -0.57% | +0.04% | -1.27% | -0.16% | 7.893 | 7.938 | 7.854 | 7.851 | 5.809 | 5.883 | 5.788 | 5.797 |
| Second | S512 | 0 | -1.82% | -1.11% | -1.10% | -1.08% | 7.488 | 7.624 | 7.571 | 7.656 | 5.384 | 5.443 | 5.402 | 5.460 |
| Second | S704 | 14 | +10.88% | +9.16% | +24.44% | +23.66% | 9.182 | 8.183 | 9.187 | 8.345 | 7.073 | 5.344 | 7.062 | 5.391 |
| Second | S768 | 0 | +1.25% | -0.62% | +1.46% | -0.04% | 8.484 | 8.378 | 8.447 | 8.499 | 5.412 | 5.333 | 5.316 | 5.318 |
| Second | S831 | 0 | +0.08% | +0.26% | -2.04% | +0.05% | 8.628 | 8.622 | 8.659 | 8.637 | 5.530 | 5.643 | 5.457 | 5.455 |
| Second | S832 | 0 | +0.12% | +0.06% | +0.96% | -1.36% | 8.576 | 8.566 | 8.682 | 8.677 | 5.491 | 5.438 | 5.450 | 5.525 |
| Second | S864 | 7 | +1.44% | -0.62% | +2.86% | +0.80% | 9.717 | 9.577 | 9.551 | 9.610 | 7.493 | 7.279 | 7.412 | 7.352 |
| Second | S895 | 0 | +0.86% | +1.23% | +0.86% | +0.53% | 8.770 | 8.695 | 8.892 | 8.783 | 5.486 | 5.439 | 5.512 | 5.483 |
| Second | S896 | 0 | +0.87% | -1.46% | +0.10% | -3.12% | 9.127 | 9.047 | 9.088 | 9.220 | 5.405 | 5.400 | 5.384 | 5.552 |
| Second | S897 | 6 | +4.95% | +3.71% | +23.22% | +21.66% | 9.571 | 9.097 | 9.445 | 9.094 | 7.128 | 5.473 | 6.991 | 5.477 |
| Second | S960 | 0 | +0.06% | +0.53% | -1.95% | -0.40% | 9.673 | 9.667 | 9.598 | 9.547 | 5.333 | 5.437 | 5.405 | 5.427 |
| Second | S1792 | 4 | +1.05% | -0.49% | +23.04% | +22.47% | 14.456 | 14.305 | 14.412 | 14.482 | 7.239 | 5.572 | 7.304 | 5.663 |

### Every miss

GPU counts and caller times list the candidate first and the faster matched control second. The last column checks whether the candidate also exceeded the faster repeat by more than 10%.

| Session | Batch | Fit | Rule | Control | GPU counts | Rule ms | Control ms | Overhead | Also vs repeat |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | S831 | 110203 | EarlyAxes | FixedAxes | 192 / 256 | 10.376 | 8.641 | +20.08% | Yes |
| First | S512 | 110204 | EarlyAxes | FixedAxes | 128 / 256 | 9.660 | 8.779 | +10.03% | Yes |
| First | S704 | 110204 | EarlyAxes | FixedAxes | 192 / 256 | 9.857 | 8.743 | +12.75% | No |
| First | S831 | 110204 | EarlyAxes | FixedAxes | 192 / 256 | 11.497 | 10.109 | +13.72% | Yes |
| First | S832 | 110205 | EarlyAxes | FixedAxes | 192 / 256 | 12.331 | 10.516 | +17.26% | Yes |
| First | S864 | 110205 | EarlyAxes | FixedAxes | 192 / 256 | 11.505 | 10.294 | +11.77% | Yes |
| First | S960 | 110206 | EarlyAxes | Flex8 | 256 / 128 | 14.854 | 12.354 | +20.23% | Yes |
| First | S512 | 110206 | EarlyAxes | FixedAxes | 128 / 256 | 11.278 | 10.160 | +11.01% | Yes |
| First | S128 | 110207 | EarlyAxes | Flex8 | 128 / 128 | 7.624 | 6.489 | +17.48% | Yes |
| First | S897 | 110207 | EarlyAxes | FixedAxes | 256 / 256 | 12.977 | 11.623 | +11.64% | No |
| First | S960 | 110208 | EarlyAxes | FixedAxes | 256 / 256 | 19.260 | 15.744 | +22.33% | Yes |
| First | S128 | 110204 | StepAxes | Flex8 | 128 / 128 | 7.054 | 6.045 | +16.69% | No |
| First | S704 | 110204 | StepAxes | FixedAxes | 64 / 256 | 10.325 | 8.743 | +18.09% | Yes |
| First | S831 | 110204 | StepAxes | FixedAxes | 192 / 256 | 12.349 | 10.109 | +22.16% | Yes |
| First | S832 | 110204 | StepAxes | FixedAxes | 192 / 256 | 11.611 | 10.281 | +12.93% | No |
| First | S832 | 110205 | StepAxes | FixedAxes | 192 / 256 | 11.658 | 10.516 | +10.87% | No |
| First | S864 | 110205 | StepAxes | FixedAxes | 192 / 256 | 12.459 | 10.294 | +21.04% | Yes |
| First | S895 | 110205 | StepAxes | FixedAxes | 192 / 256 | 14.077 | 12.662 | +11.17% | Yes |
| First | S895 | 110206 | StepAxes | FixedAxes | 192 / 256 | 12.894 | 11.588 | +11.27% | No |
| First | S512 | 110206 | StepAxes | FixedAxes | 128 / 256 | 11.275 | 10.160 | +10.97% | Yes |
| First | S704 | 110206 | StepAxes | FixedAxes | 64 / 256 | 12.012 | 10.416 | +15.33% | No |
| First | S128 | 110207 | StepAxes | Flex8 | 128 / 128 | 7.223 | 6.489 | +11.30% | No |
| First | S704 | 110207 | StepAxes | FixedAxes | 64 / 256 | 15.934 | 13.218 | +20.54% | Yes |
| First | S897 | 110207 | StepAxes | FixedAxes | 256 / 256 | 13.825 | 11.623 | +18.94% | No |
| First | S960 | 110208 | StepAxes | FixedAxes | 256 / 256 | 18.511 | 15.744 | +17.57% | Yes |
| Second | S768 | 110207 | EarlyAxes | FixedAxes | 192 / 256 | 11.507 | 9.498 | +21.15% | No |
| Second | S128 | 110202 | EarlyAxes | Flex8 | 128 / 128 | 5.828 | 4.961 | +17.47% | Yes |
| Second | S831 | 110207 | StepAxes | FixedAxes | 192 / 256 | 9.883 | 8.886 | +11.21% | No |
| Second | S768 | 110207 | StepAxes | FixedAxes | 192 / 256 | 10.994 | 9.498 | +15.76% | No |
| Second | S704 | 110207 | StepAxes | FixedAxes | 64 / 256 | 10.421 | 9.386 | +11.03% | Yes |
| Second | S895 | 110207 | StepAxes | FixedAxes | 192 / 256 | 10.154 | 8.999 | +12.83% | Yes |
| Second | S704 | 110206 | StepAxes | FixedAxes | 64 / 256 | 8.521 | 7.527 | +13.20% | Yes |
| Second | S704 | 110205 | StepAxes | FixedAxes | 64 / 256 | 8.890 | 7.944 | +11.90% | No |
| Second | S895 | 110203 | StepAxes | FixedAxes | 192 / 256 | 8.437 | 7.599 | +11.03% | No |
| Second | S704 | 110203 | StepAxes | FixedAxes | 64 / 256 | 8.792 | 7.685 | +14.41% | Yes |
| Second | S128 | 110202 | StepAxes | Flex8 | 128 / 128 | 5.559 | 4.961 | +12.05% | Yes |

## Extra

### Effect of allocating 192 earlier

Q and L count small grids scoring at most five and 15 respectively. GPU quotas are Flex8, StepAxes and EarlyAxes. Savings and wins compare EarlyAxes with StepAxes. Inside counts StepAxes and EarlyAxes pairs within 10% of the faster control, out of eight each.

| Session | Batch | Q | L | GPU quotas | Flex8 | FixedAxes | StepAxes | EarlyAxes | Saved | Wins | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S639-1 | 128 | 767 | 128 / 128 / 128 | 10.285 | 9.625 | 10.477 | 10.376 | +0.97% | 3 | 5 / 6 |
| First | S640-2 | 128 | 768 | 128 / 128 / 192 | 10.465 | 10.456 | 10.618 | 10.725 | -1.01% | 6 | 5 / 6 |
| First | S672-3 | 128 | 800 | 128 / 128 / 192 | 10.903 | 10.101 | 11.176 | 10.343 | +7.46% | 8 | 4 / 8 |
| First | S704-4 | 128 | 832 | 128 / 128 / 192 | 10.856 | 10.095 | 11.019 | 10.432 | +5.33% | 6 | 5 / 8 |
| First | S736-5 | 127 | 864 | 64 / 64 / 192 | 11.867 | 10.370 | 11.425 | 10.543 | +7.72% | 8 | 5 / 8 |
| First | S767-6 | 128 | 895 | 128 / 128 / 192 | 11.447 | 10.305 | 11.240 | 11.027 | +1.90% | 4 | 6 / 6 |
| First | S768-7 | 128 | 896 | 128 / 192 / 192 | 11.468 | 10.232 | 10.694 | 11.128 | -4.05% | 3 | 8 / 6 |
| First | S639-8 | 127 | 767 | 64 / 64 / 64 | 10.328 | 9.247 | 10.407 | 10.158 | +2.39% | 5 | 3 / 5 |
| First | S640-9 | 128 | 768 | 128 / 128 / 192 | 10.713 | 9.901 | 10.810 | 10.255 | +5.13% | 7 | 6 / 8 |
| First | S704-10 | 128 | 832 | 128 / 128 / 192 | 10.838 | 9.798 | 10.633 | 10.119 | +4.84% | 6 | 7 / 7 |
| First | S767-11 | 128 | 895 | 128 / 128 / 192 | 11.520 | 10.341 | 11.377 | 11.220 | +1.38% | 5 | 3 / 5 |
| First | S768-12 | 128 | 896 | 128 / 192 / 192 | 10.826 | 10.312 | 10.806 | 10.634 | +1.60% | 4 | 6 / 7 |
| Second | S639-1 | 128 | 767 | 128 / 128 / 128 | 8.424 | 7.984 | 8.469 | 8.369 | +1.18% | 6 | 6 / 7 |
| Second | S640-2 | 127 | 768 | 64 / 64 / 192 | 8.251 | 7.662 | 8.161 | 7.866 | +3.61% | 5 | 6 / 8 |
| Second | S672-3 | 127 | 800 | 64 / 64 / 192 | 8.628 | 7.721 | 8.747 | 8.182 | +6.46% | 8 | 2 / 6 |
| Second | S704-4 | 128 | 832 | 128 / 128 / 192 | 8.644 | 8.228 | 8.920 | 8.404 | +5.78% | 8 | 6 / 8 |
| Second | S736-5 | 128 | 864 | 128 / 128 / 192 | 9.054 | 8.487 | 9.281 | 8.890 | +4.22% | 7 | 6 / 8 |
| Second | S767-6 | 128 | 895 | 128 / 128 / 192 | 8.979 | 8.248 | 8.905 | 8.594 | +3.49% | 7 | 5 / 8 |
| Second | S768-7 | 127 | 896 | 64 / 192 / 192 | 9.417 | 9.811 | 8.855 | 8.772 | +0.94% | 6 | 8 / 8 |
| Second | S639-8 | 128 | 767 | 128 / 128 / 128 | 8.651 | 8.184 | 8.720 | 8.835 | -1.33% | 3 | 7 / 4 |
| Second | S640-9 | 128 | 768 | 128 / 128 / 192 | 8.241 | 7.730 | 8.362 | 7.896 | +5.57% | 8 | 4 / 8 |
| Second | S704-10 | 128 | 832 | 128 / 128 / 192 | 8.616 | 8.249 | 8.850 | 8.459 | +4.42% | 7 | 5 / 8 |
| Second | S767-11 | 128 | 895 | 128 / 128 / 192 | 9.250 | 8.809 | 9.400 | 8.906 | +5.26% | 7 | 6 / 8 |
| Second | S768-12 | 127 | 896 | 64 / 192 / 192 | 9.308 | 8.662 | 8.931 | 9.041 | -1.23% | 2 | 8 / 8 |

### Effect of GPU ordering at 256

Moved counts positions where the order changes. Each comparison fixes the members, the CPU order and solver work. Savings compare Axes with stable order separately for the original and repeated calls. GPU command duration overlaps CPU work.

| Session | Batch | Moved | Caller saved | Repeat saved | GPU saved | GPU repeat saved | Stable | Axes | Stable repeat | Axes repeat | GPU stable | GPU Axes | GPU stable repeat | GPU Axes repeat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S639-1 | 0 | -1.17% | -1.40% | -1.41% | +3.86% | 9.513 | 9.625 | 9.485 | 9.618 | 5.810 | 5.891 | 6.053 | 5.820 |
| First | S640-2 | 0 | -2.29% | +2.76% | +4.04% | -0.77% | 10.222 | 10.456 | 10.306 | 10.021 | 6.332 | 6.076 | 6.125 | 6.173 |
| First | S672-3 | 0 | -1.93% | -5.04% | +0.02% | -0.53% | 9.910 | 10.101 | 9.832 | 10.328 | 5.898 | 5.897 | 5.764 | 5.794 |
| First | S704-4 | 0 | -4.32% | -2.44% | -0.28% | +0.30% | 9.676 | 10.095 | 9.746 | 9.984 | 5.724 | 5.741 | 5.862 | 5.844 |
| First | S736-5 | 4 | +7.53% | +1.40% | +20.47% | +22.01% | 11.214 | 10.370 | 10.557 | 10.409 | 7.481 | 5.949 | 7.435 | 5.798 |
| First | S767-6 | 0 | +2.10% | -2.29% | +1.89% | -0.97% | 10.526 | 10.305 | 10.521 | 10.762 | 6.050 | 5.936 | 5.879 | 5.937 |
| First | S768-7 | 0 | +0.41% | +2.72% | -2.23% | +1.94% | 10.274 | 10.232 | 10.552 | 10.265 | 5.752 | 5.880 | 5.823 | 5.710 |
| First | S639-8 | 3 | +7.75% | +5.60% | +21.63% | +21.49% | 10.024 | 9.247 | 9.733 | 9.188 | 7.290 | 5.713 | 6.968 | 5.471 |
| First | S640-9 | 0 | -0.91% | -6.84% | -0.49% | +2.17% | 9.813 | 9.901 | 9.746 | 10.413 | 5.670 | 5.698 | 5.754 | 5.629 |
| First | S704-10 | 0 | -3.43% | -2.37% | +2.72% | +1.33% | 9.473 | 9.798 | 9.813 | 10.045 | 5.773 | 5.615 | 5.738 | 5.662 |
| First | S767-11 | 0 | +0.11% | +5.79% | -6.03% | -4.37% | 10.352 | 10.341 | 10.653 | 10.036 | 5.712 | 6.056 | 5.761 | 6.013 |
| First | S768-12 | 0 | -3.40% | +4.35% | -3.02% | +3.46% | 9.973 | 10.312 | 10.409 | 9.956 | 5.521 | 5.688 | 5.825 | 5.623 |
| Second | S639-1 | 0 | +0.86% | +1.66% | -0.60% | -1.32% | 8.052 | 7.984 | 8.095 | 7.960 | 5.419 | 5.451 | 5.431 | 5.503 |
| Second | S640-2 | 5 | +14.34% | +12.67% | +20.83% | +21.65% | 8.945 | 7.662 | 8.918 | 7.788 | 6.853 | 5.426 | 6.886 | 5.395 |
| Second | S672-3 | 7 | +16.39% | +14.93% | +27.61% | +24.70% | 9.234 | 7.721 | 9.219 | 7.843 | 7.281 | 5.271 | 7.186 | 5.411 |
| Second | S704-4 | 0 | -1.38% | -2.66% | +0.12% | -0.36% | 8.116 | 8.228 | 8.096 | 8.311 | 5.497 | 5.490 | 5.457 | 5.477 |
| Second | S736-5 | 0 | +1.88% | -0.66% | -0.46% | +0.17% | 8.650 | 8.487 | 8.252 | 8.306 | 5.498 | 5.524 | 5.413 | 5.404 |
| Second | S767-6 | 0 | +0.22% | +1.30% | -0.79% | +5.41% | 8.266 | 8.248 | 8.398 | 8.289 | 5.339 | 5.381 | 5.649 | 5.343 |
| Second | S768-7 | 0 | -2.48% | -2.87% | -0.03% | -0.71% | 9.574 | 9.811 | 9.556 | 9.830 | 7.492 | 7.494 | 7.448 | 7.501 |
| Second | S639-8 | 0 | -1.87% | -1.57% | -2.46% | -2.20% | 8.034 | 8.184 | 8.068 | 8.195 | 5.348 | 5.479 | 5.393 | 5.512 |
| Second | S640-9 | 0 | -0.70% | -0.11% | -1.65% | -0.02% | 7.676 | 7.730 | 7.622 | 7.631 | 5.373 | 5.462 | 5.366 | 5.367 |
| Second | S704-10 | 0 | +1.33% | -2.16% | -0.04% | -1.30% | 8.360 | 8.249 | 8.118 | 8.293 | 5.699 | 5.701 | 5.678 | 5.751 |
| Second | S767-11 | 0 | -1.72% | -1.89% | +0.29% | -1.35% | 8.660 | 8.809 | 8.576 | 8.739 | 5.346 | 5.331 | 5.328 | 5.400 |
| Second | S768-12 | 5 | +8.20% | +10.68% | +25.89% | +27.39% | 9.436 | 8.662 | 9.620 | 8.593 | 7.255 | 5.377 | 7.422 | 5.389 |

### Every miss

GPU counts and caller times list the candidate first and the faster matched control second. The last column checks whether the candidate also exceeded the faster repeat by more than 10%.

| Session | Batch | Fit | Rule | Control | GPU counts | Rule ms | Control ms | Overhead | Also vs repeat |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | S639-8 | 110201 | EarlyAxes | FixedAxes | 64 / 256 | 8.830 | 7.660 | +15.28% | Yes |
| First | S704-10 | 110202 | EarlyAxes | FixedAxes | 192 / 256 | 11.072 | 9.134 | +21.22% | Yes |
| First | S767-11 | 110202 | EarlyAxes | FixedAxes | 192 / 256 | 12.182 | 10.497 | +16.06% | Yes |
| First | S639-1 | 110203 | EarlyAxes | Flex8 | 128 / 128 | 9.600 | 8.603 | +11.59% | No |
| First | S639-8 | 110204 | EarlyAxes | FixedAxes | 64 / 256 | 11.233 | 9.309 | +20.67% | Yes |
| First | S767-11 | 110205 | EarlyAxes | FixedAxes | 192 / 256 | 10.105 | 9.129 | +10.68% | No |
| First | S767-6 | 110205 | EarlyAxes | FixedAxes | 192 / 256 | 10.929 | 9.753 | +12.06% | No |
| First | S768-7 | 110205 | EarlyAxes | FixedAxes | 192 / 256 | 9.845 | 8.745 | +12.57% | No |
| First | S767-11 | 110206 | EarlyAxes | FixedAxes | 192 / 256 | 17.462 | 14.693 | +18.84% | Yes |
| First | S768-7 | 110206 | EarlyAxes | FixedAxes | 192 / 256 | 17.588 | 12.425 | +41.55% | Yes |
| First | S768-12 | 110207 | EarlyAxes | FixedAxes | 192 / 256 | 15.500 | 13.172 | +17.67% | Yes |
| First | S640-2 | 110207 | EarlyAxes | Flex8 | 192 / 128 | 17.583 | 14.420 | +21.93% | Yes |
| First | S639-1 | 110208 | EarlyAxes | FixedAxes | 128 / 256 | 14.142 | 11.953 | +18.32% | Yes |
| First | S639-8 | 110208 | EarlyAxes | FixedAxes | 64 / 256 | 11.352 | 10.126 | +12.10% | Yes |
| First | S640-2 | 110208 | EarlyAxes | FixedAxes | 192 / 256 | 11.330 | 9.786 | +15.77% | No |
| First | S767-6 | 110208 | EarlyAxes | FixedAxes | 192 / 256 | 11.779 | 10.678 | +10.31% | No |
| First | S736-5 | 110201 | StepAxes | FixedAxes | 64 / 256 | 9.495 | 8.342 | +13.82% | Yes |
| First | S639-8 | 110201 | StepAxes | FixedAxes | 64 / 256 | 8.942 | 7.660 | +16.74% | Yes |
| First | S736-5 | 110202 | StepAxes | FixedAxes | 64 / 256 | 9.153 | 8.103 | +12.95% | Yes |
| First | S640-9 | 110202 | StepAxes | FixedAxes | 128 / 256 | 9.807 | 8.797 | +11.47% | No |
| First | S704-10 | 110202 | StepAxes | FixedAxes | 128 / 256 | 10.828 | 9.134 | +18.55% | No |
| First | S704-4 | 110202 | StepAxes | Flex8 | 128 / 128 | 12.873 | 10.506 | +22.54% | Yes |
| First | S639-1 | 110203 | StepAxes | Flex8 | 128 / 128 | 9.562 | 8.603 | +11.14% | No |
| First | S767-11 | 110203 | StepAxes | FixedAxes | 128 / 256 | 10.454 | 9.249 | +13.03% | Yes |
| First | S639-8 | 110204 | StepAxes | FixedAxes | 64 / 256 | 11.385 | 9.309 | +22.30% | Yes |
| First | S640-2 | 110204 | StepAxes | FixedAxes | 128 / 256 | 10.514 | 9.416 | +11.66% | Yes |
| First | S672-3 | 110205 | StepAxes | FixedAxes | 128 / 256 | 9.915 | 8.806 | +12.59% | No |
| First | S767-11 | 110205 | StepAxes | FixedAxes | 128 / 256 | 10.089 | 9.129 | +10.51% | No |
| First | S639-1 | 110205 | StepAxes | FixedAxes | 128 / 256 | 9.831 | 8.763 | +12.19% | No |
| First | S639-8 | 110205 | StepAxes | FixedAxes | 64 / 256 | 10.301 | 9.254 | +11.32% | Yes |
| First | S640-2 | 110205 | StepAxes | Flex8 | 128 / 128 | 10.505 | 9.544 | +10.06% | No |
| First | S704-4 | 110206 | StepAxes | FixedAxes | 128 / 256 | 11.314 | 10.282 | +10.04% | No |
| First | S767-11 | 110206 | StepAxes | FixedAxes | 128 / 256 | 16.478 | 14.693 | +12.15% | Yes |
| First | S768-12 | 110206 | StepAxes | FixedAxes | 192 / 256 | 12.572 | 10.931 | +15.01% | No |
| First | S639-8 | 110206 | StepAxes | FixedAxes | 64 / 256 | 12.162 | 10.543 | +15.36% | No |
| First | S640-9 | 110206 | StepAxes | FixedAxes | 128 / 256 | 13.171 | 11.182 | +17.78% | Yes |
| First | S672-3 | 110206 | StepAxes | FixedAxes | 128 / 256 | 12.541 | 11.182 | +12.16% | No |
| First | S768-12 | 110207 | StepAxes | FixedAxes | 192 / 256 | 15.585 | 13.172 | +18.32% | Yes |
| First | S767-6 | 110207 | StepAxes | FixedAxes | 128 / 256 | 14.595 | 13.250 | +10.15% | Yes |
| First | S639-8 | 110207 | StepAxes | FixedAxes | 64 / 256 | 11.675 | 10.066 | +15.98% | Yes |
| First | S672-3 | 110207 | StepAxes | FixedAxes | 128 / 256 | 16.377 | 13.472 | +21.56% | Yes |
| First | S704-4 | 110207 | StepAxes | FixedAxes | 128 / 256 | 14.483 | 12.079 | +19.91% | Yes |
| First | S767-11 | 110207 | StepAxes | FixedAxes | 128 / 256 | 11.440 | 10.048 | +13.85% | Yes |
| First | S736-5 | 110207 | StepAxes | FixedAxes | 64 / 256 | 14.449 | 12.687 | +13.89% | Yes |
| First | S639-1 | 110208 | StepAxes | FixedAxes | 128 / 256 | 15.064 | 11.953 | +26.03% | Yes |
| First | S640-2 | 110208 | StepAxes | FixedAxes | 128 / 256 | 10.869 | 9.786 | +11.06% | No |
| First | S672-3 | 110208 | StepAxes | FixedAxes | 128 / 256 | 10.633 | 9.643 | +10.27% | Yes |
| First | S767-11 | 110208 | StepAxes | FixedAxes | 128 / 256 | 12.880 | 11.311 | +13.87% | Yes |
| First | S767-6 | 110208 | StepAxes | FixedAxes | 128 / 256 | 12.904 | 10.678 | +20.85% | Yes |
| Second | S639-8 | 110208 | EarlyAxes | FixedAxes | 128 / 256 | 10.467 | 9.503 | +10.14% | No |
| Second | S639-8 | 110207 | EarlyAxes | FixedAxes | 128 / 256 | 8.982 | 7.937 | +13.16% | No |
| Second | S639-8 | 110206 | EarlyAxes | FixedAxes | 128 / 256 | 9.072 | 8.160 | +11.18% | Yes |
| Second | S639-1 | 110204 | EarlyAxes | FixedAxes | 128 / 256 | 8.556 | 7.627 | +12.18% | No |
| Second | S672-3 | 110203 | EarlyAxes | FixedAxes | 192 / 256 | 8.476 | 7.684 | +10.30% | No |
| Second | S639-8 | 110202 | EarlyAxes | FixedAxes | 128 / 256 | 10.089 | 8.844 | +14.07% | Yes |
| Second | S672-3 | 110201 | EarlyAxes | FixedAxes | 192 / 256 | 8.258 | 7.379 | +11.91% | Yes |
| Second | S639-8 | 110208 | StepAxes | FixedAxes | 128 / 256 | 10.598 | 9.503 | +11.52% | No |
| Second | S767-6 | 110207 | StepAxes | FixedAxes | 128 / 256 | 9.440 | 8.471 | +11.44% | Yes |
| Second | S736-5 | 110207 | StepAxes | FixedAxes | 128 / 256 | 9.897 | 8.838 | +11.98% | Yes |
| Second | S672-3 | 110207 | StepAxes | FixedAxes | 64 / 256 | 9.278 | 8.214 | +12.95% | Yes |
| Second | S640-9 | 110207 | StepAxes | FixedAxes | 128 / 256 | 8.519 | 7.480 | +13.89% | Yes |
| Second | S640-2 | 110207 | StepAxes | FixedAxes | 64 / 256 | 8.235 | 7.428 | +10.87% | Yes |
| Second | S704-4 | 110206 | StepAxes | FixedAxes | 128 / 256 | 8.718 | 7.514 | +16.02% | Yes |
| Second | S672-3 | 110206 | StepAxes | FixedAxes | 64 / 256 | 8.012 | 7.260 | +10.37% | No |
| Second | S640-9 | 110206 | StepAxes | FixedAxes | 128 / 256 | 8.272 | 7.404 | +11.72% | Yes |
| Second | S639-1 | 110206 | StepAxes | FixedAxes | 128 / 256 | 9.978 | 8.913 | +11.95% | Yes |
| Second | S767-11 | 110205 | StepAxes | FixedAxes | 128 / 256 | 9.118 | 8.151 | +11.86% | Yes |
| Second | S672-3 | 110205 | StepAxes | FixedAxes | 64 / 256 | 9.069 | 7.908 | +14.68% | Yes |
| Second | S704-4 | 110204 | StepAxes | FixedAxes | 128 / 256 | 9.257 | 8.076 | +14.63% | No |
| Second | S704-10 | 110204 | StepAxes | FixedAxes | 128 / 256 | 9.028 | 8.187 | +10.27% | No |
| Second | S639-1 | 110204 | StepAxes | FixedAxes | 128 / 256 | 8.399 | 7.627 | +10.12% | No |
| Second | S767-11 | 110203 | StepAxes | FixedAxes | 128 / 256 | 8.600 | 7.684 | +11.92% | Yes |
| Second | S704-10 | 110203 | StepAxes | FixedAxes | 128 / 256 | 8.440 | 7.660 | +10.17% | No |
| Second | S672-3 | 110203 | StepAxes | FixedAxes | 64 / 256 | 9.092 | 7.684 | +18.32% | No |
| Second | S767-6 | 110202 | StepAxes | FixedAxes | 128 / 256 | 8.870 | 7.953 | +11.53% | No |
| Second | S736-5 | 110202 | StepAxes | Flex8 | 128 / 128 | 12.193 | 9.850 | +23.78% | Yes |
| Second | S672-3 | 110202 | StepAxes | FixedAxes | 64 / 256 | 8.715 | 7.354 | +18.50% | Yes |
| Second | S640-9 | 110202 | StepAxes | FixedAxes | 128 / 256 | 8.357 | 7.443 | +12.28% | Yes |
| Second | S767-6 | 110201 | StepAxes | FixedAxes | 128 / 256 | 9.106 | 8.155 | +11.66% | No |
| Second | S704-10 | 110201 | StepAxes | FixedAxes | 128 / 256 | 8.811 | 7.692 | +14.54% | No |
| Second | S672-3 | 110201 | StepAxes | FixedAxes | 64 / 256 | 8.784 | 7.379 | +19.04% | Yes |
| Second | S640-9 | 110201 | StepAxes | FixedAxes | 128 / 256 | 8.799 | 7.511 | +17.15% | Yes |
| Second | S640-2 | 110201 | StepAxes | FixedAxes | 64 / 256 | 8.661 | 7.771 | +11.45% | No |

## Transfer

### Effect of allocating 192 earlier

Q and L count small grids scoring at most five and 15 respectively. GPU quotas are Flex8, StepAxes and EarlyAxes. Savings and wins compare EarlyAxes with StepAxes. Inside counts StepAxes and EarlyAxes pairs within 10% of the faster control, out of eight each.

| Session | Batch | Q | L | GPU quotas | Flex8 | FixedAxes | StepAxes | EarlyAxes | Saved | Wins | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Pure slalom | 0 | 2048 | 0 / 256 / 256 | 20.885 | 19.375 | 19.209 | 18.566 | +3.35% | 5 | 7 / 8 |
| First | Half forks | 0 | 1024 | 0 / 256 / 256 | 13.404 | 12.108 | 12.118 | 12.182 | -0.53% | 4 | 8 / 8 |
| First | Low 64 | 64 | 1792 | 64 / 256 / 256 | 17.920 | 16.236 | 16.581 | 16.471 | +0.66% | 4 | 7 / 7 |
| First | Low 192 | 192 | 576 | 192 / 192 / 192 | 8.486 | 8.915 | 8.506 | 8.445 | +0.72% | 5 | 7 / 8 |
| First | Edge 255 | 255 | 1791 | 192 / 256 / 256 | 15.740 | 15.950 | 16.167 | 16.387 | -1.37% | 3 | 7 / 7 |
| First | Edge 256 | 256 | 1792 | 256 / 256 / 256 | 15.700 | 15.733 | 15.804 | 15.570 | +1.48% | 6 | 8 / 8 |
| First | Islands 448 | 448 | 1248 | 448 / 448 / 448 | 11.477 | 12.103 | 11.215 | 11.227 | -0.11% | 6 | 8 / 7 |
| First | Balanced | 1020 | 1536 | 512 / 512 / 512 | 10.840 | 12.202 | 11.037 | 11.073 | -0.32% | 3 | 7 / 7 |
| Second | Pure slalom | 0 | 2048 | 0 / 256 / 256 | 16.450 | 14.894 | 15.110 | 15.110 | -0.00% | 5 | 8 / 8 |
| Second | Half forks | 0 | 1024 | 0 / 256 / 256 | 10.598 | 10.333 | 10.392 | 10.319 | +0.70% | 5 | 8 / 8 |
| Second | Low 64 | 63 | 1792 | 0 / 256 / 256 | 14.232 | 12.989 | 13.235 | 13.226 | +0.07% | 2 | 8 / 7 |
| Second | Low 192 | 191 | 576 | 128 / 128 / 128 | 6.989 | 7.392 | 7.050 | 7.015 | +0.49% | 5 | 8 / 8 |
| Second | Edge 255 | 255 | 1791 | 192 / 256 / 256 | 14.001 | 13.913 | 13.941 | 13.966 | -0.18% | 4 | 8 / 8 |
| Second | Edge 256 | 256 | 1792 | 256 / 256 / 256 | 13.694 | 13.722 | 13.950 | 13.874 | +0.55% | 4 | 8 / 8 |
| Second | Islands 448 | 447 | 1248 | 384 / 384 / 384 | 9.328 | 9.798 | 9.658 | 9.396 | +2.71% | 6 | 7 / 8 |
| Second | Balanced | 1021 | 1536 | 512 / 512 / 512 | 9.048 | 9.875 | 9.136 | 9.101 | +0.38% | 4 | 8 / 8 |

### Effect of GPU ordering at 256

Moved counts positions where the order changes. Each comparison fixes the members, the CPU order and solver work. Savings compare Axes with stable order separately for the original and repeated calls. GPU command duration overlaps CPU work.

| Session | Batch | Moved | Caller saved | Repeat saved | GPU saved | GPU repeat saved | Stable | Axes | Stable repeat | Axes repeat | GPU stable | GPU Axes | GPU stable repeat | GPU Axes repeat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Pure slalom | 0 | -3.97% | +1.45% | +1.80% | -2.73% | 18.635 | 19.375 | 18.915 | 18.640 | 8.717 | 8.560 | 8.409 | 8.639 |
| First | Half forks | 0 | +2.71% | -2.37% | -0.20% | +0.69% | 12.446 | 12.108 | 11.819 | 12.099 | 8.600 | 8.617 | 8.723 | 8.662 |
| First | Low 64 | 0 | +1.66% | +1.99% | -0.55% | +2.37% | 16.511 | 16.236 | 16.655 | 16.323 | 8.422 | 8.468 | 8.596 | 8.393 |
| First | Low 192 | 0 | -1.04% | -0.75% | +0.06% | +0.05% | 8.823 | 8.915 | 8.408 | 8.471 | 5.695 | 5.691 | 5.549 | 5.547 |
| First | Edge 255 | 0 | +2.93% | -1.49% | +1.17% | -2.32% | 16.432 | 15.950 | 16.111 | 16.351 | 4.821 | 4.764 | 4.804 | 4.915 |
| First | Edge 256 | 0 | +0.97% | -1.65% | -2.37% | +2.16% | 15.887 | 15.733 | 16.259 | 16.528 | 2.733 | 2.798 | 2.891 | 2.829 |
| First | Islands 448 | 0 | -3.39% | -0.87% | -4.24% | -9.23% | 11.706 | 12.103 | 11.769 | 11.871 | 2.794 | 2.913 | 2.828 | 3.089 |
| First | Balanced | 0 | -3.03% | +2.76% | +1.42% | +1.41% | 11.844 | 12.202 | 12.042 | 11.709 | 2.951 | 2.909 | 2.953 | 2.912 |
| Second | Pure slalom | 0 | +1.48% | -1.11% | +0.75% | -2.28% | 15.118 | 14.894 | 15.088 | 15.255 | 8.164 | 8.104 | 8.138 | 8.324 |
| Second | Half forks | 0 | -1.99% | +0.82% | -0.26% | +1.49% | 10.131 | 10.333 | 10.361 | 10.276 | 7.992 | 8.013 | 8.117 | 7.996 |
| Second | Low 64 | 19 | -0.55% | -0.21% | +4.05% | +3.24% | 12.918 | 12.989 | 13.157 | 13.185 | 7.960 | 7.637 | 8.018 | 7.758 |
| Second | Low 192 | 3 | +0.99% | +0.25% | +2.25% | +1.40% | 7.466 | 7.392 | 7.497 | 7.479 | 5.465 | 5.342 | 5.463 | 5.386 |
| Second | Edge 255 | 0 | -0.08% | +0.29% | -1.34% | +0.09% | 13.902 | 13.913 | 14.014 | 13.974 | 4.813 | 4.877 | 4.816 | 4.812 |
| Second | Edge 256 | 0 | +1.59% | +0.60% | -2.72% | -1.16% | 13.944 | 13.722 | 13.929 | 13.846 | 2.869 | 2.947 | 2.902 | 2.936 |
| Second | Islands 448 | 0 | +2.87% | +1.80% | -3.31% | -1.35% | 10.087 | 9.798 | 10.083 | 9.902 | 2.812 | 2.905 | 2.824 | 2.862 |
| Second | Balanced | 0 | +0.92% | -1.22% | -0.20% | +0.32% | 9.966 | 9.875 | 9.970 | 10.091 | 2.678 | 2.683 | 2.692 | 2.684 |

### Every miss

GPU counts and caller times list the candidate first and the faster matched control second. The last column checks whether the candidate also exceeded the faster repeat by more than 10%.

| Session | Batch | Fit | Rule | Control | GPU counts | Rule ms | Control ms | Overhead | Also vs repeat |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | Balanced | 110203 | EarlyAxes | Flex8 | 512 / 512 | 12.029 | 10.656 | +12.88% | No |
| First | Low 64 | 110205 | EarlyAxes | FixedAxes | 256 / 256 | 18.365 | 15.955 | +15.11% | No |
| First | Edge 255 | 110206 | EarlyAxes | Flex8 | 256 / 192 | 22.029 | 19.189 | +14.81% | No |
| First | Islands 448 | 110206 | EarlyAxes | FixedAxes | 448 / 256 | 15.043 | 13.475 | +11.63% | No |
| First | Edge 255 | 110202 | StepAxes | FixedAxes | 256 / 256 | 16.710 | 15.137 | +10.39% | Yes |
| First | Low 64 | 110205 | StepAxes | FixedAxes | 256 / 256 | 18.551 | 15.955 | +16.27% | No |
| First | Balanced | 110206 | StepAxes | Flex8 | 512 / 512 | 16.055 | 14.525 | +10.54% | Yes |
| First | Pure slalom | 110207 | StepAxes | Flex8 | 256 / 0 | 32.299 | 27.818 | +16.11% | Yes |
| First | Low 192 | 110208 | StepAxes | FixedAxes | 192 / 256 | 10.623 | 9.540 | +11.35% | No |
| Second | Low 64 | 110204 | EarlyAxes | FixedAxes | 256 / 256 | 13.805 | 12.262 | +12.58% | No |
| Second | Islands 448 | 110208 | StepAxes | Flex8 | 384 / 384 | 13.859 | 11.687 | +18.58% | No |
