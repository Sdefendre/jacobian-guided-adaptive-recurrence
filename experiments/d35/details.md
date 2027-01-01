# D3.5 · Batches and latency misses

[Findings](README.md) · [Protocol](protocol.md) · [Explorer](results.html) · [Unrounded summary](summary.json)

Caller times in milliseconds average eight fit medians of ten calls each. Q and L count small mazes with wall scores at most five and 15. GPU counts list Direct256 then Switch640. The final column counts pairs within 10% of the faster original control, in Direct256, Switch640, DirectRepeat, SwitchRepeat order.

## Main

### Caller means

| Session | Batch | Q | L | GPU counts | Flex8 | FixedAxes | Direct256 | Switch640 | DirectRepeat | SwitchRepeat | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S128 | 128 | 256 | 128 / 128 | 5.872 | 8.174 | 5.971 | 5.918 | 5.947 | 5.839 | 8 / 7 / 8 / 8 |
| First | S512 | 128 | 640 | 128 / 256 | 8.285 | 8.361 | 8.184 | 8.363 | 8.127 | 8.194 | 8 / 6 / 8 / 7 |
| First | S704 | 128 | 832 | 256 / 256 | 9.643 | 8.823 | 8.727 | 8.794 | 8.783 | 8.789 | 8 / 8 / 8 / 8 |
| First | S768 | 128 | 896 | 256 / 256 | 10.298 | 9.918 | 9.920 | 9.645 | 9.869 | 9.650 | 7 / 8 / 8 / 7 |
| First | S831 | 128 | 959 | 256 / 256 | 9.891 | 9.063 | 9.106 | 9.093 | 9.274 | 9.088 | 8 / 8 / 8 / 8 |
| First | S832 | 128 | 960 | 256 / 256 | 10.850 | 9.942 | 9.929 | 9.860 | 9.991 | 10.176 | 8 / 8 / 8 / 8 |
| First | S864 | 128 | 992 | 256 / 256 | 9.991 | 9.336 | 9.396 | 9.177 | 9.174 | 9.280 | 8 / 8 / 8 / 8 |
| First | S895 | 128 | 1023 | 256 / 256 | 10.172 | 9.345 | 9.478 | 9.485 | 9.532 | 9.422 | 8 / 8 / 8 / 8 |
| First | S896 | 128 | 1024 | 256 / 256 | 10.760 | 10.100 | 10.224 | 10.229 | 10.074 | 10.066 | 8 / 7 / 8 / 8 |
| First | S897 | 128 | 1025 | 256 / 256 | 10.144 | 9.317 | 9.378 | 9.356 | 9.354 | 9.312 | 8 / 8 / 8 / 8 |
| First | S960 | 128 | 1088 | 256 / 256 | 11.056 | 10.355 | 10.258 | 10.251 | 10.410 | 10.098 | 8 / 8 / 8 / 8 |
| First | S1792 | 128 | 1920 | 256 / 256 | 17.043 | 15.888 | 16.063 | 16.163 | 16.035 | 15.932 | 7 / 8 / 7 / 8 |
| Second | S128 | 127 | 256 | 64 / 64 | 14.979 | 14.339 | 16.005 | 15.087 | 15.203 | 15.461 | 4 / 4 / 4 / 4 |
| Second | S512 | 128 | 640 | 128 / 256 | 12.968 | 12.105 | 13.171 | 12.391 | 13.024 | 12.366 | 4 / 3 / 5 / 4 |
| Second | S704 | 125 | 832 | 256 / 256 | 18.183 | 17.479 | 17.377 | 16.906 | 16.629 | 17.413 | 8 / 8 / 8 / 8 |
| Second | S768 | 128 | 896 | 256 / 256 | 46.705 | 37.741 | 30.908 | 43.390 | 37.950 | 41.990 | 8 / 6 / 7 / 6 |
| Second | S831 | 127 | 959 | 256 / 256 | 25.491 | 24.608 | 24.021 | 23.860 | 23.800 | 22.202 | 7 / 7 / 8 / 8 |
| Second | S832 | 128 | 960 | 256 / 256 | 25.145 | 21.784 | 20.150 | 19.643 | 19.794 | 19.918 | 8 / 8 / 8 / 8 |
| Second | S864 | 128 | 992 | 256 / 256 | 21.670 | 18.220 | 24.973 | 19.766 | 18.296 | 19.346 | 7 / 7 / 8 / 8 |
| Second | S895 | 128 | 1023 | 256 / 256 | 17.175 | 15.516 | 17.676 | 15.572 | 16.515 | 16.144 | 7 / 8 / 7 / 8 |
| Second | S896 | 128 | 1024 | 256 / 256 | 48.051 | 40.938 | 41.214 | 50.382 | 40.098 | 45.196 | 6 / 5 / 8 / 6 |
| Second | S897 | 128 | 1025 | 256 / 256 | 21.116 | 19.884 | 18.051 | 25.110 | 18.700 | 19.718 | 8 / 6 / 7 / 7 |
| Second | S960 | 128 | 1088 | 256 / 256 | 21.315 | 18.683 | 18.013 | 18.583 | 18.898 | 18.352 | 8 / 8 / 7 / 8 |
| Second | S1792 | 128 | 1920 | 256 / 256 | 19.206 | 18.903 | 20.427 | 19.273 | 18.456 | 19.328 | 7 / 7 / 8 / 7 |

### Earlier switch against the corresponding direct call

Savings are relative to Direct256 or DirectRepeat. Parentheses count strictly faster pairs. The final four columns report mean device time in milliseconds, which overlaps CPU work.

| Session | Batch | Switch vs Direct | Repeat vs repeat | Direct GPU | Switch GPU | DirectRepeat GPU | SwitchRepeat GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S128 | +0.89% (4/8) | +1.82% (6/8) | 1.456 | 1.464 | 1.455 | 1.459 |
| First | S512 | -2.19% (4/8) | -0.83% (5/8) | 1.585 | 6.000 | 1.578 | 5.890 |
| First | S704 | -0.76% (3/8) | -0.08% (3/8) | 6.166 | 6.055 | 5.981 | 6.098 |
| First | S768 | +2.78% (4/8) | +2.21% (4/8) | 6.146 | 6.121 | 6.101 | 6.153 |
| First | S831 | +0.14% (3/8) | +2.01% (5/8) | 5.963 | 5.842 | 5.870 | 5.827 |
| First | S832 | +0.69% (5/8) | -1.85% (1/8) | 6.072 | 6.261 | 6.257 | 6.398 |
| First | S864 | +2.34% (5/8) | -1.16% (2/8) | 5.627 | 5.760 | 6.013 | 5.684 |
| First | S895 | -0.07% (5/8) | +1.15% (6/8) | 5.655 | 5.981 | 5.793 | 5.811 |
| First | S896 | -0.05% (4/8) | +0.08% (4/8) | 5.995 | 5.841 | 6.025 | 5.944 |
| First | S897 | +0.24% (4/8) | +0.45% (4/8) | 5.780 | 5.572 | 5.835 | 5.694 |
| First | S960 | +0.07% (4/8) | +3.00% (6/8) | 6.162 | 6.120 | 6.265 | 6.200 |
| First | S1792 | -0.62% (4/8) | +0.64% (4/8) | 6.206 | 6.129 | 6.201 | 6.221 |
| Second | S128 | +5.74% (6/8) | -1.69% (4/8) | 1.605 | 1.670 | 1.668 | 1.896 |
| Second | S512 | +5.92% (4/8) | +5.06% (4/8) | 1.444 | 6.363 | 1.450 | 5.795 |
| Second | S704 | +2.71% (7/8) | -4.72% (3/8) | 6.789 | 6.893 | 6.530 | 6.475 |
| Second | S768 | -40.39% (4/8) | -10.64% (4/8) | 9.236 | 9.047 | 8.490 | 9.179 |
| Second | S831 | +0.67% (5/8) | +6.71% (6/8) | 7.518 | 7.742 | 7.593 | 7.273 |
| Second | S832 | +2.51% (7/8) | -0.63% (3/8) | 7.614 | 7.294 | 6.800 | 6.699 |
| Second | S864 | +20.85% (6/8) | -5.74% (3/8) | 6.466 | 6.552 | 6.430 | 6.577 |
| Second | S895 | +11.90% (5/8) | +2.25% (5/8) | 6.605 | 6.782 | 6.540 | 6.505 |
| Second | S896 | -22.25% (4/8) | -12.71% (4/8) | 10.570 | 10.215 | 9.967 | 9.937 |
| Second | S897 | -39.11% (4/8) | -5.45% (3/8) | 6.108 | 7.035 | 6.150 | 5.760 |
| Second | S960 | -3.17% (4/8) | +2.89% (4/8) | 6.372 | 5.617 | 5.560 | 6.071 |
| Second | S1792 | +5.65% (5/8) | -4.72% (3/8) | 5.448 | 5.448 | 5.447 | 5.449 |

### Every miss

Same order compares both CPU and GPU assignments. The next columns mark misses of the original against the faster repeated control, of the repeated candidate against the faster original control, and of both candidates against both sets of controls.

| Session | Batch | Fit | Rule | Control | GPU counts | Rule ms | Control ms | Excess | Same order | Vs repeats | Repeat missed | All four |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S512 | 110201 | Switch640 | Flex8 | 256 / 128 | 7.371 | 6.453 | +14.22% | No | Yes | Yes | Yes |
| First | S128 | 110201 | Switch640 | Flex8 | 128 / 128 | 6.283 | 5.514 | +13.94% | Yes | No | No | No |
| First | S896 | 110202 | Switch640 | FixedAxes | 256 / 256 | 9.462 | 8.302 | +13.97% | Yes | No | No | No |
| First | S512 | 110203 | Switch640 | FixedAxes | 256 / 256 | 9.855 | 8.767 | +12.42% | Yes | Yes | No | No |
| First | S1792 | 110203 | Direct256 | FixedAxes | 256 / 256 | 17.192 | 15.545 | +10.59% | Yes | No | Yes | No |
| First | S768 | 110208 | Direct256 | FixedAxes | 256 / 256 | 11.324 | 10.279 | +10.16% | Yes | No | No | No |
| Second | S512 | 110208 | Switch640 | Flex8 | 256 / 128 | 7.594 | 6.605 | +14.98% | No | Yes | Yes | Yes |
| Second | S512 | 110207 | Switch640 | Flex8 | 256 / 128 | 6.827 | 6.099 | +11.94% | No | Yes | Yes | Yes |
| Second | S512 | 110206 | Switch640 | Flex8 | 256 / 128 | 6.936 | 6.074 | +14.20% | No | Yes | Yes | Yes |
| Second | S512 | 110205 | Switch640 | Flex8 | 256 / 128 | 7.426 | 6.378 | +16.43% | No | Yes | Yes | Yes |
| Second | S512 | 110204 | Switch640 | FixedAxes | 256 / 256 | 38.906 | 35.006 | +11.14% | Yes | No | No | No |
| Second | S768 | 110204 | Switch640 | FixedAxes | 256 / 256 | 62.184 | 51.087 | +21.72% | Yes | Yes | Yes | Yes |
| Second | S896 | 110204 | Switch640 | FixedAxes | 256 / 256 | 111.305 | 87.023 | +27.90% | Yes | Yes | Yes | Yes |
| Second | S128 | 110204 | Switch640 | FixedAxes | 64 / 256 | 10.868 | 8.270 | +31.42% | No | Yes | Yes | Yes |
| Second | S831 | 110204 | Switch640 | FixedAxes | 256 / 256 | 33.232 | 28.865 | +15.13% | Yes | No | No | No |
| Second | S897 | 110204 | Switch640 | FixedAxes | 256 / 256 | 34.837 | 27.515 | +26.61% | Yes | Yes | Yes | Yes |
| Second | S1792 | 110203 | Switch640 | FixedAxes | 256 / 256 | 34.313 | 28.097 | +22.12% | Yes | Yes | Yes | Yes |
| Second | S768 | 110203 | Switch640 | FixedAxes | 256 / 256 | 157.848 | 121.899 | +29.49% | Yes | Yes | Yes | Yes |
| Second | S128 | 110203 | Switch640 | FixedAxes | 64 / 256 | 30.801 | 26.771 | +15.05% | No | Yes | Yes | Yes |
| Second | S896 | 110202 | Switch640 | FixedAxes | 256 / 256 | 130.892 | 85.040 | +53.92% | Yes | Yes | No | No |
| Second | S128 | 110202 | Switch640 | FixedAxes | 64 / 256 | 29.085 | 24.631 | +18.08% | No | Yes | Yes | Yes |
| Second | S897 | 110202 | Switch640 | FixedAxes | 256 / 256 | 103.795 | 68.501 | +51.52% | Yes | Yes | No | No |
| Second | S864 | 110202 | Switch640 | FixedAxes | 256 / 256 | 93.739 | 82.059 | +14.23% | Yes | Yes | No | No |
| Second | S896 | 110201 | Switch640 | Flex8 | 256 / 128 | 64.144 | 56.690 | +13.15% | No | No | Yes | No |
| Second | S128 | 110201 | Switch640 | FixedAxes | 64 / 256 | 30.698 | 25.504 | +20.36% | No | No | Yes | No |
| Second | S512 | 110204 | Direct256 | FixedAxes | 128 / 256 | 43.437 | 35.006 | +24.09% | No | Yes | Yes | Yes |
| Second | S896 | 110204 | Direct256 | FixedAxes | 256 / 256 | 105.307 | 87.023 | +21.01% | Yes | Yes | No | No |
| Second | S128 | 110204 | Direct256 | FixedAxes | 64 / 256 | 10.561 | 8.270 | +27.70% | No | Yes | Yes | Yes |
| Second | S895 | 110204 | Direct256 | FixedAxes | 256 / 256 | 69.287 | 51.881 | +33.55% | Yes | Yes | Yes | Yes |
| Second | S831 | 110204 | Direct256 | FixedAxes | 256 / 256 | 33.257 | 28.865 | +15.22% | Yes | No | No | No |
| Second | S1792 | 110203 | Direct256 | FixedAxes | 256 / 256 | 38.504 | 28.097 | +37.04% | Yes | Yes | No | No |
| Second | S128 | 110203 | Direct256 | FixedAxes | 64 / 256 | 35.876 | 26.771 | +34.01% | No | Yes | Yes | Yes |
| Second | S512 | 110203 | Direct256 | FixedAxes | 128 / 256 | 13.209 | 11.972 | +10.33% | No | No | No | No |
| Second | S128 | 110202 | Direct256 | FixedAxes | 64 / 256 | 29.633 | 24.631 | +20.31% | No | Yes | Yes | Yes |
| Second | S512 | 110202 | Direct256 | FixedAxes | 128 / 256 | 11.781 | 10.472 | +12.50% | No | No | Yes | No |
| Second | S864 | 110202 | Direct256 | FixedAxes | 256 / 256 | 134.440 | 82.059 | +63.83% | Yes | Yes | No | No |
| Second | S512 | 110201 | Direct256 | FixedAxes | 128 / 256 | 11.800 | 10.353 | +13.97% | No | Yes | Yes | Yes |
| Second | S896 | 110201 | Direct256 | Flex8 | 256 / 128 | 62.719 | 56.690 | +10.64% | No | No | No | No |
| Second | S128 | 110201 | Direct256 | FixedAxes | 64 / 256 | 32.402 | 25.504 | +27.04% | No | Yes | Yes | Yes |

### Completion times for the misses

Each last column counts rounds with CPU last then Metal last, out of ten. Exact ties count toward neither. CPU and Metal finish are median offsets in ms from caller start. Post is the median time from the later completion to return. Each timing cell lists the rule first, then its faster original control. A zero Metal finish means no GPU cases.

| Session | Batch | Fit | Rule | Control | Rule last | Control last | CPU finish | Metal finish | Post |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | S512 | 110201 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.272 / 6.042 | 6.922 / 2.999 | 0.443 / 0.432 |
| First | S128 | 110201 | Switch640 | Flex8 | 10 / 0 | 10 / 0 | 5.856 / 5.126 | 3.030 / 2.961 | 0.463 / 0.400 |
| First | S896 | 110202 | Switch640 | FixedAxes | 10 / 0 | 8 / 2 | 8.812 / 7.749 | 6.875 / 6.922 | 0.559 / 0.551 |
| First | S512 | 110203 | Switch640 | FixedAxes | 5 / 5 | 5 / 5 | 7.792 / 7.751 | 8.239 / 7.873 | 0.542 / 0.507 |
| First | S1792 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 16.741 / 15.059 | 8.683 / 8.275 | 0.491 / 0.481 |
| First | S768 | 110208 | Direct256 | FixedAxes | 7 / 3 | 8 / 2 | 10.619 / 9.245 | 10.190 / 9.387 | 0.616 / 0.598 |
| Second | S512 | 110208 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.442 / 6.165 | 7.138 / 2.701 | 0.447 / 0.440 |
| Second | S512 | 110207 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.073 / 5.717 | 6.431 / 2.773 | 0.412 / 0.381 |
| Second | S512 | 110206 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.028 / 5.675 | 6.490 / 2.628 | 0.421 / 0.398 |
| Second | S512 | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.219 / 5.968 | 7.010 / 2.800 | 0.430 / 0.408 |
| Second | S512 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 36.588 / 32.850 | 32.399 / 30.287 | 2.274 / 2.168 |
| Second | S768 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 59.701 / 48.438 | 45.283 / 45.814 | 2.474 / 2.514 |
| Second | S896 | 110204 | Switch640 | FixedAxes | 9 / 1 | 10 / 0 | 108.611 / 84.854 | 45.728 / 64.137 | 2.693 / 2.663 |
| Second | S128 | 110204 | Switch640 | FixedAxes | 10 / 0 | 4 / 6 | 10.250 / 7.112 | 3.199 / 7.557 | 0.672 / 0.652 |
| Second | S831 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 31.811 / 27.944 | 8.580 / 13.980 | 0.762 / 0.928 |
| Second | S897 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 34.071 / 26.648 | 26.816 / 15.388 | 0.809 / 0.827 |
| Second | S1792 | 110203 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 33.565 / 27.405 | 11.406 / 10.762 | 0.701 / 0.691 |
| Second | S768 | 110203 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 144.742 / 117.577 | 46.941 / 64.931 | 2.943 / 3.129 |
| Second | S128 | 110203 | Switch640 | FixedAxes | 10 / 0 | 6 / 4 | 28.808 / 22.889 | 24.320 / 23.485 | 1.993 / 2.188 |
| Second | S896 | 110202 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 128.713 / 79.778 | 52.823 / 50.057 | 2.510 / 2.892 |
| Second | S128 | 110202 | Switch640 | FixedAxes | 10 / 0 | 6 / 4 | 27.087 / 19.759 | 24.463 / 23.272 | 2.010 / 2.007 |
| Second | S897 | 110202 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 101.169 / 65.936 | 58.263 / 39.589 | 2.641 / 2.705 |
| Second | S864 | 110202 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 88.391 / 77.287 | 44.553 / 46.228 | 2.699 / 2.482 |
| Second | S896 | 110201 | Switch640 | Flex8 | 10 / 0 | 10 / 0 | 61.802 / 54.315 | 59.191 / 35.942 | 2.347 / 2.292 |
| Second | S128 | 110201 | Switch640 | FixedAxes | 10 / 0 | 5 / 5 | 28.162 / 22.059 | 25.544 / 22.646 | 2.506 / 2.351 |
| Second | S512 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 41.287 / 32.850 | 32.177 / 30.287 | 2.248 / 2.168 |
| Second | S896 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 101.370 / 84.854 | 43.935 / 64.137 | 2.832 / 2.663 |
| Second | S128 | 110204 | Direct256 | FixedAxes | 10 / 0 | 4 / 6 | 9.908 / 7.112 | 3.182 / 7.557 | 0.662 / 0.652 |
| Second | S895 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 66.784 / 49.888 | 49.334 / 39.735 | 2.476 / 2.188 |
| Second | S831 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 32.122 / 27.944 | 17.387 / 13.980 | 1.135 / 0.928 |
| Second | S1792 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 37.680 / 27.405 | 13.578 / 10.762 | 0.691 / 0.691 |
| Second | S128 | 110203 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 33.788 / 22.889 | 23.764 / 23.485 | 2.057 / 2.188 |
| Second | S512 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 12.497 / 11.263 | 3.246 / 7.169 | 0.705 / 0.697 |
| Second | S128 | 110202 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 27.611 / 19.759 | 25.216 / 23.272 | 2.024 / 2.007 |
| Second | S512 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 11.121 / 9.805 | 3.543 / 7.013 | 0.686 / 0.676 |
| Second | S864 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 128.946 / 77.287 | 46.678 / 46.228 | 4.020 / 2.482 |
| Second | S512 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 11.194 / 9.728 | 3.192 / 7.276 | 0.603 / 0.594 |
| Second | S896 | 110201 | Direct256 | Flex8 | 10 / 0 | 10 / 0 | 60.312 / 54.315 | 50.434 / 35.942 | 2.315 / 2.292 |
| Second | S128 | 110201 | Direct256 | FixedAxes | 10 / 0 | 5 / 5 | 29.973 / 22.059 | 25.709 / 22.646 | 2.423 / 2.351 |

## Extra

### Caller means

| Session | Batch | Q | L | GPU counts | Flex8 | FixedAxes | Direct256 | Switch640 | DirectRepeat | SwitchRepeat | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S160-1 | 128 | 288 | 128 / 128 | 5.336 | 7.748 | 5.370 | 5.330 | 5.317 | 5.444 | 8 / 8 / 8 / 8 |
| First | S192-2 | 127 | 320 | 64 / 64 | 6.445 | 7.993 | 6.309 | 6.423 | 6.476 | 6.465 | 8 / 8 / 7 / 8 |
| First | S256-3 | 126 | 384 | 64 / 64 | 6.434 | 9.834 | 6.507 | 6.510 | 6.462 | 6.451 | 8 / 8 / 8 / 8 |
| First | S320-4 | 127 | 448 | 64 / 64 | 7.354 | 8.345 | 7.269 | 7.199 | 7.132 | 7.328 | 8 / 8 / 8 / 8 |
| First | S383-5 | 127 | 511 | 64 / 64 | 8.195 | 8.600 | 8.261 | 8.024 | 8.376 | 7.857 | 7 / 8 / 7 / 8 |
| First | S384-6 | 128 | 512 | 128 / 128 | 7.457 | 7.823 | 7.417 | 7.308 | 7.295 | 7.239 | 7 / 8 / 8 / 8 |
| First | S416-7 | 127 | 544 | 64 / 64 | 8.642 | 8.606 | 8.460 | 8.891 | 8.628 | 8.656 | 8 / 7 / 7 / 7 |
| First | S448-8 | 127 | 576 | 64 / 64 | 7.710 | 8.086 | 7.741 | 7.627 | 7.664 | 7.737 | 8 / 8 / 8 / 7 |
| First | S512-9 | 128 | 640 | 128 / 256 | 7.999 | 8.062 | 7.956 | 8.249 | 7.941 | 8.309 | 7 / 8 / 8 / 8 |
| First | S576-10 | 128 | 704 | 128 / 256 | 8.906 | 8.507 | 8.774 | 8.606 | 8.687 | 8.558 | 7 / 8 / 8 / 8 |
| First | S639-11 | 128 | 767 | 128 / 256 | 8.996 | 8.503 | 8.963 | 8.434 | 8.954 | 8.700 | 7 / 8 / 7 / 7 |
| First | S640-12 | 128 | 768 | 256 / 256 | 8.978 | 8.611 | 8.552 | 8.428 | 8.563 | 8.509 | 8 / 8 / 8 / 7 |
| First | S672-13 | 126 | 800 | 256 / 256 | 9.310 | 9.602 | 9.545 | 9.691 | 9.655 | 9.557 | 7 / 5 / 6 / 6 |
| First | S704-14 | 128 | 832 | 256 / 256 | 9.126 | 8.964 | 8.954 | 8.602 | 8.755 | 8.677 | 8 / 8 / 8 / 8 |
| First | S736-15 | 127 | 864 | 256 / 256 | 10.246 | 9.282 | 9.301 | 9.316 | 9.322 | 9.323 | 8 / 8 / 8 / 8 |
| First | S767-16 | 128 | 895 | 256 / 256 | 9.806 | 9.006 | 9.185 | 9.111 | 9.197 | 9.003 | 8 / 8 / 8 / 8 |
| Second | S160-1 | 127 | 288 | 64 / 64 | 21.936 | 22.771 | 21.469 | 20.042 | 24.957 | 22.963 | 6 / 6 / 4 / 6 |
| Second | S192-2 | 128 | 320 | 128 / 128 | 16.302 | 15.778 | 16.300 | 16.454 | 16.656 | 16.795 | 5 / 5 / 5 / 5 |
| Second | S256-3 | 127 | 384 | 64 / 64 | 12.585 | 12.217 | 12.303 | 11.610 | 11.985 | 12.346 | 6 / 6 / 5 / 6 |
| Second | S320-4 | 128 | 448 | 128 / 128 | 13.811 | 13.768 | 11.710 | 11.342 | 11.558 | 11.969 | 7 / 7 / 7 / 7 |
| Second | S383-5 | 128 | 511 | 128 / 128 | 15.919 | 13.412 | 14.311 | 17.454 | 15.106 | 15.482 | 5 / 6 / 5 / 6 |
| Second | S384-6 | 128 | 512 | 128 / 128 | 31.808 | 27.776 | 30.845 | 34.370 | 35.480 | 31.540 | 5 / 4 / 5 / 5 |
| Second | S416-7 | 128 | 544 | 128 / 128 | 19.418 | 18.201 | 19.959 | 20.493 | 19.973 | 20.633 | 4 / 4 / 4 / 4 |
| Second | S448-8 | 128 | 576 | 128 / 128 | 8.682 | 8.846 | 8.798 | 8.572 | 8.798 | 8.640 | 5 / 5 / 5 / 5 |
| Second | S512-9 | 128 | 640 | 128 / 256 | 13.295 | 12.637 | 12.799 | 12.066 | 12.777 | 12.413 | 5 / 4 / 5 / 4 |
| Second | S576-10 | 128 | 704 | 128 / 256 | 24.688 | 22.388 | 27.417 | 20.335 | 25.543 | 24.572 | 4 / 8 / 5 / 5 |
| Second | S639-11 | 125 | 767 | 64 / 256 | 21.061 | 19.300 | 18.467 | 17.819 | 25.630 | 16.852 | 5 / 8 / 4 / 8 |
| Second | S640-12 | 128 | 768 | 256 / 256 | 22.772 | 20.438 | 28.731 | 21.665 | 22.316 | 29.385 | 6 / 7 / 6 / 6 |
| Second | S672-13 | 128 | 800 | 256 / 256 | 10.790 | 10.403 | 10.649 | 11.122 | 10.949 | 11.419 | 7 / 7 / 7 / 6 |
| Second | S704-14 | 128 | 832 | 256 / 256 | 49.209 | 53.767 | 39.271 | 31.585 | 36.081 | 38.988 | 7 / 7 / 8 / 8 |
| Second | S736-15 | 128 | 864 | 256 / 256 | 28.069 | 24.439 | 25.476 | 24.501 | 24.762 | 24.749 | 6 / 7 / 8 / 7 |
| Second | S767-16 | 127 | 895 | 256 / 256 | 14.420 | 13.609 | 13.361 | 13.425 | 13.121 | 13.657 | 8 / 8 / 8 / 8 |

### Earlier switch against the corresponding direct call

Savings are relative to Direct256 or DirectRepeat. Parentheses count strictly faster pairs. The final four columns report mean device time in milliseconds, which overlaps CPU work.

| Session | Batch | Switch vs Direct | Repeat vs repeat | Direct GPU | Switch GPU | DirectRepeat GPU | SwitchRepeat GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S160-1 | +0.74% (5/8) | -2.39% (3/8) | 1.447 | 1.448 | 1.446 | 1.444 |
| First | S192-2 | -1.82% (1/8) | +0.17% (5/8) | 1.512 | 1.514 | 1.518 | 1.515 |
| First | S256-3 | -0.05% (5/8) | +0.18% (5/8) | 1.818 | 1.819 | 1.820 | 1.809 |
| First | S320-4 | +0.97% (2/8) | -2.76% (4/8) | 1.386 | 1.391 | 1.383 | 1.402 |
| First | S383-5 | +2.87% (4/8) | +6.19% (6/8) | 1.787 | 1.710 | 1.692 | 1.702 |
| First | S384-6 | +1.48% (6/8) | +0.78% (6/8) | 1.384 | 1.390 | 1.391 | 1.383 |
| First | S416-7 | -5.09% (1/8) | -0.33% (3/8) | 1.493 | 1.503 | 1.487 | 1.507 |
| First | S448-8 | +1.47% (7/8) | -0.96% (4/8) | 1.495 | 1.490 | 1.487 | 1.482 |
| First | S512-9 | -3.68% (2/8) | -4.64% (0/8) | 1.373 | 5.918 | 1.372 | 6.090 |
| First | S576-10 | +1.92% (5/8) | +1.48% (5/8) | 1.417 | 6.028 | 1.415 | 6.095 |
| First | S639-11 | +5.89% (7/8) | +2.83% (6/8) | 1.591 | 5.750 | 1.643 | 5.996 |
| First | S640-12 | +1.45% (5/8) | +0.63% (4/8) | 6.042 | 5.809 | 5.989 | 5.927 |
| First | S672-13 | -1.53% (3/8) | +1.01% (3/8) | 7.386 | 7.496 | 7.528 | 7.340 |
| First | S704-14 | +3.93% (7/8) | +0.89% (6/8) | 5.955 | 5.894 | 5.789 | 5.796 |
| First | S736-15 | -0.17% (3/8) | -0.02% (5/8) | 5.970 | 6.063 | 5.826 | 5.911 |
| First | S767-16 | +0.81% (3/8) | +2.12% (5/8) | 5.723 | 5.845 | 5.790 | 5.873 |
| Second | S160-1 | +6.65% (3/8) | +7.99% (6/8) | 2.224 | 2.278 | 2.579 | 2.548 |
| Second | S192-2 | -0.95% (3/8) | -0.83% (3/8) | 2.192 | 2.441 | 1.667 | 2.244 |
| Second | S256-3 | +5.63% (5/8) | -3.01% (3/8) | 1.484 | 1.484 | 1.501 | 1.477 |
| Second | S320-4 | +3.14% (4/8) | -3.55% (2/8) | 1.512 | 1.523 | 1.524 | 1.534 |
| Second | S383-5 | -21.96% (2/8) | -2.48% (3/8) | 2.028 | 2.029 | 2.029 | 2.027 |
| Second | S384-6 | -11.43% (5/8) | +11.11% (3/8) | 3.447 | 3.216 | 3.448 | 3.185 |
| Second | S416-7 | -2.67% (4/8) | -3.30% (4/8) | 2.101 | 2.333 | 2.354 | 2.402 |
| Second | S448-8 | +2.57% (4/8) | +1.80% (1/8) | 1.583 | 1.583 | 1.584 | 1.583 |
| Second | S512-9 | +5.73% (4/8) | +2.86% (4/8) | 1.442 | 5.629 | 1.448 | 5.811 |
| Second | S576-10 | +25.83% (4/8) | +3.80% (3/8) | 2.579 | 7.926 | 2.579 | 7.969 |
| Second | S639-11 | +3.51% (4/8) | +34.25% (4/8) | 1.449 | 6.527 | 1.441 | 5.793 |
| Second | S640-12 | +24.59% (6/8) | -31.67% (6/8) | 7.889 | 7.187 | 7.037 | 7.227 |
| Second | S672-13 | -4.45% (3/8) | -4.29% (4/8) | 5.453 | 5.821 | 5.499 | 6.015 |
| Second | S704-14 | +19.57% (5/8) | -8.06% (3/8) | 9.438 | 9.154 | 9.407 | 9.157 |
| Second | S736-15 | +3.83% (5/8) | +0.05% (5/8) | 9.482 | 7.718 | 8.119 | 7.104 |
| Second | S767-16 | -0.48% (4/8) | -4.08% (2/8) | 6.004 | 6.172 | 5.744 | 6.018 |

### Every miss

Same order compares both CPU and GPU assignments. The next columns mark misses of the original against the faster repeated control, of the repeated candidate against the faster original control, and of both candidates against both sets of controls.

| Session | Batch | Fit | Rule | Control | GPU counts | Rule ms | Control ms | Excess | Same order | Vs repeats | Repeat missed | All four |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S672-13 | 110201 | Switch640 | Flex8 | 256 / 64 | 9.287 | 7.374 | +25.94% | No | Yes | Yes | Yes |
| First | S672-13 | 110202 | Switch640 | FixedAxes | 256 / 256 | 10.218 | 8.987 | +13.70% | Yes | Yes | No | No |
| First | S672-13 | 110203 | Switch640 | Flex8 | 256 / 64 | 9.409 | 8.396 | +12.07% | No | Yes | Yes | Yes |
| First | S416-7 | 110205 | Switch640 | FixedAxes | 64 / 256 | 10.592 | 8.918 | +18.77% | No | Yes | Yes | Yes |
| First | S672-13 | 110201 | Direct256 | Flex8 | 256 / 64 | 9.471 | 7.374 | +28.44% | No | Yes | Yes | Yes |
| First | S576-10 | 110202 | Direct256 | FixedAxes | 128 / 256 | 8.377 | 7.558 | +10.83% | No | No | No | No |
| First | S383-5 | 110205 | Direct256 | FixedAxes | 64 / 256 | 14.044 | 12.136 | +15.73% | No | No | Yes | No |
| First | S639-11 | 110205 | Direct256 | FixedAxes | 128 / 256 | 11.232 | 10.137 | +10.81% | No | Yes | No | No |
| First | S384-6 | 110206 | Direct256 | FixedAxes | 128 / 256 | 8.715 | 7.786 | +11.93% | No | Yes | No | No |
| First | S512-9 | 110206 | Direct256 | FixedAxes | 128 / 256 | 9.790 | 8.812 | +11.09% | No | Yes | No | No |
| Second | S512-9 | 110208 | Switch640 | Flex8 | 256 / 128 | 7.630 | 6.525 | +16.93% | No | Yes | Yes | Yes |
| Second | S512-9 | 110207 | Switch640 | Flex8 | 256 / 128 | 7.316 | 6.208 | +17.84% | No | Yes | Yes | Yes |
| Second | S512-9 | 110206 | Switch640 | Flex8 | 256 / 128 | 7.145 | 6.098 | +17.19% | No | Yes | Yes | Yes |
| Second | S512-9 | 110205 | Switch640 | Flex8 | 256 / 128 | 7.329 | 6.402 | +14.47% | No | Yes | Yes | Yes |
| Second | S256-3 | 110204 | Switch640 | FixedAxes | 64 / 256 | 36.567 | 32.283 | +13.27% | No | Yes | Yes | Yes |
| Second | S383-5 | 110204 | Switch640 | FixedAxes | 128 / 256 | 79.513 | 45.696 | +74.00% | No | Yes | Yes | No |
| Second | S736-15 | 110204 | Switch640 | FixedAxes | 256 / 256 | 20.211 | 17.189 | +17.58% | Yes | No | Yes | No |
| Second | S416-7 | 110204 | Switch640 | FixedAxes | 128 / 256 | 12.130 | 10.570 | +14.76% | No | Yes | Yes | Yes |
| Second | S320-4 | 110204 | Switch640 | FixedAxes | 128 / 256 | 12.568 | 10.299 | +22.03% | No | No | Yes | No |
| Second | S704-14 | 110204 | Switch640 | FixedAxes | 256 / 256 | 64.305 | 57.961 | +10.95% | Yes | No | No | No |
| Second | S160-1 | 110204 | Switch640 | FixedAxes | 64 / 256 | 40.895 | 34.916 | +17.12% | No | Yes | Yes | Yes |
| Second | S384-6 | 110204 | Switch640 | FixedAxes | 128 / 256 | 132.662 | 88.953 | +49.14% | No | Yes | No | No |
| Second | S383-5 | 110203 | Switch640 | FixedAxes | 128 / 256 | 13.992 | 11.056 | +26.55% | No | Yes | Yes | Yes |
| Second | S192-2 | 110203 | Switch640 | Flex8 | 128 / 128 | 37.142 | 31.077 | +19.52% | Yes | Yes | Yes | Yes |
| Second | S416-7 | 110203 | Switch640 | FixedAxes | 128 / 256 | 48.215 | 38.251 | +26.05% | No | Yes | Yes | Yes |
| Second | S640-12 | 110203 | Switch640 | FixedAxes | 256 / 256 | 15.619 | 12.501 | +24.94% | Yes | Yes | Yes | Yes |
| Second | S384-6 | 110203 | Switch640 | FixedAxes | 128 / 256 | 43.567 | 39.488 | +10.33% | No | No | Yes | No |
| Second | S256-3 | 110203 | Switch640 | FixedAxes | 64 / 256 | 9.343 | 7.932 | +17.79% | No | Yes | Yes | Yes |
| Second | S448-8 | 110203 | Switch640 | FixedAxes | 128 / 256 | 15.751 | 14.041 | +12.18% | No | Yes | Yes | Yes |
| Second | S192-2 | 110202 | Switch640 | FixedAxes | 128 / 256 | 30.122 | 26.371 | +14.22% | No | No | Yes | No |
| Second | S416-7 | 110202 | Switch640 | FixedAxes | 128 / 256 | 38.334 | 33.354 | +14.93% | No | Yes | Yes | Yes |
| Second | S384-6 | 110202 | Switch640 | FixedAxes | 128 / 256 | 66.310 | 55.495 | +19.49% | No | No | Yes | No |
| Second | S448-8 | 110202 | Switch640 | FixedAxes | 128 / 256 | 10.885 | 9.217 | +18.10% | No | Yes | Yes | Yes |
| Second | S416-7 | 110201 | Switch640 | FixedAxes | 128 / 256 | 41.568 | 34.126 | +21.81% | No | Yes | Yes | Yes |
| Second | S160-1 | 110201 | Switch640 | FixedAxes | 64 / 256 | 9.495 | 8.001 | +18.68% | No | Yes | Yes | Yes |
| Second | S384-6 | 110201 | Switch640 | FixedAxes | 128 / 256 | 9.457 | 8.222 | +15.01% | No | Yes | Yes | Yes |
| Second | S448-8 | 110201 | Switch640 | FixedAxes | 128 / 256 | 11.144 | 9.747 | +14.33% | No | Yes | Yes | Yes |
| Second | S672-13 | 110201 | Switch640 | FixedAxes | 256 / 256 | 20.343 | 15.143 | +34.35% | Yes | Yes | Yes | Yes |
| Second | S192-2 | 110201 | Switch640 | FixedAxes | 128 / 256 | 35.226 | 30.217 | +16.58% | No | Yes | Yes | Yes |
| Second | S256-3 | 110204 | Direct256 | FixedAxes | 64 / 256 | 41.273 | 32.283 | +27.85% | No | Yes | Yes | Yes |
| Second | S383-5 | 110204 | Direct256 | FixedAxes | 128 / 256 | 55.169 | 45.696 | +20.73% | No | No | Yes | No |
| Second | S576-10 | 110204 | Direct256 | FixedAxes | 128 / 256 | 16.984 | 14.775 | +14.95% | No | Yes | Yes | Yes |
| Second | S736-15 | 110204 | Direct256 | FixedAxes | 256 / 256 | 20.917 | 17.189 | +21.69% | Yes | No | No | No |
| Second | S416-7 | 110204 | Direct256 | FixedAxes | 128 / 256 | 11.903 | 10.570 | +12.61% | No | Yes | Yes | Yes |
| Second | S640-12 | 110204 | Direct256 | FixedAxes | 256 / 256 | 130.748 | 65.513 | +99.58% | Yes | Yes | Yes | No |
| Second | S320-4 | 110204 | Direct256 | FixedAxes | 128 / 256 | 12.670 | 10.299 | +23.03% | No | No | Yes | No |
| Second | S704-14 | 110204 | Direct256 | FixedAxes | 256 / 256 | 64.042 | 57.961 | +10.49% | Yes | No | No | No |
| Second | S160-1 | 110204 | Direct256 | FixedAxes | 64 / 256 | 41.445 | 34.916 | +18.70% | No | Yes | Yes | Yes |
| Second | S383-5 | 110203 | Direct256 | FixedAxes | 128 / 256 | 13.141 | 11.056 | +18.85% | No | Yes | Yes | Yes |
| Second | S576-10 | 110203 | Direct256 | FixedAxes | 128 / 256 | 80.837 | 62.792 | +28.74% | No | Yes | Yes | Yes |
| Second | S192-2 | 110203 | Direct256 | Flex8 | 128 / 128 | 37.687 | 31.077 | +21.27% | Yes | Yes | Yes | Yes |
| Second | S416-7 | 110203 | Direct256 | FixedAxes | 128 / 256 | 48.318 | 38.251 | +26.32% | No | Yes | Yes | No |
| Second | S640-12 | 110203 | Direct256 | FixedAxes | 256 / 256 | 13.769 | 12.501 | +10.15% | Yes | No | Yes | No |
| Second | S512-9 | 110203 | Direct256 | FixedAxes | 128 / 256 | 13.368 | 11.720 | +14.06% | No | Yes | Yes | Yes |
| Second | S384-6 | 110203 | Direct256 | FixedAxes | 128 / 256 | 49.471 | 39.488 | +25.28% | No | Yes | No | No |
| Second | S639-11 | 110203 | Direct256 | FixedAxes | 64 / 256 | 16.492 | 14.032 | +17.53% | No | Yes | Yes | Yes |
| Second | S256-3 | 110203 | Direct256 | FixedAxes | 64 / 256 | 9.138 | 7.932 | +15.21% | No | Yes | Yes | Yes |
| Second | S448-8 | 110203 | Direct256 | FixedAxes | 128 / 256 | 17.157 | 14.041 | +22.19% | No | Yes | Yes | Yes |
| Second | S576-10 | 110202 | Direct256 | FixedAxes | 128 / 256 | 15.347 | 12.460 | +23.17% | No | Yes | Yes | Yes |
| Second | S736-15 | 110202 | Direct256 | FixedAxes | 256 / 256 | 49.646 | 43.798 | +13.35% | Yes | No | No | No |
| Second | S192-2 | 110202 | Direct256 | FixedAxes | 128 / 256 | 30.437 | 26.371 | +15.42% | No | No | Yes | No |
| Second | S416-7 | 110202 | Direct256 | FixedAxes | 128 / 256 | 37.290 | 33.354 | +11.80% | No | Yes | Yes | Yes |
| Second | S512-9 | 110202 | Direct256 | FixedAxes | 128 / 256 | 11.400 | 10.032 | +13.64% | No | Yes | Yes | Yes |
| Second | S384-6 | 110202 | Direct256 | FixedAxes | 128 / 256 | 68.776 | 55.495 | +23.93% | No | No | Yes | No |
| Second | S639-11 | 110202 | Direct256 | FixedAxes | 64 / 256 | 13.179 | 11.366 | +15.95% | No | Yes | Yes | Yes |
| Second | S448-8 | 110202 | Direct256 | FixedAxes | 128 / 256 | 10.823 | 9.217 | +17.43% | No | Yes | Yes | Yes |
| Second | S383-5 | 110202 | Direct256 | FixedAxes | 128 / 256 | 13.109 | 11.861 | +10.52% | No | No | Yes | No |
| Second | S416-7 | 110201 | Direct256 | FixedAxes | 128 / 256 | 38.593 | 34.126 | +13.09% | No | Yes | Yes | Yes |
| Second | S512-9 | 110201 | Direct256 | FixedAxes | 128 / 256 | 13.566 | 10.912 | +24.32% | No | Yes | Yes | Yes |
| Second | S160-1 | 110201 | Direct256 | FixedAxes | 64 / 256 | 9.394 | 8.001 | +17.41% | No | Yes | Yes | Yes |
| Second | S384-6 | 110201 | Direct256 | FixedAxes | 128 / 256 | 9.512 | 8.222 | +15.69% | No | Yes | Yes | Yes |
| Second | S639-11 | 110201 | Direct256 | FixedAxes | 64 / 256 | 16.993 | 14.298 | +18.85% | No | Yes | Yes | Yes |
| Second | S448-8 | 110201 | Direct256 | FixedAxes | 128 / 256 | 11.074 | 9.747 | +13.62% | No | Yes | Yes | Yes |
| Second | S672-13 | 110201 | Direct256 | FixedAxes | 256 / 256 | 17.857 | 15.143 | +17.93% | Yes | No | Yes | No |
| Second | S576-10 | 110201 | Direct256 | Flex8 | 128 / 128 | 77.986 | 59.210 | +31.71% | Yes | No | No | No |
| Second | S192-2 | 110201 | Direct256 | FixedAxes | 128 / 256 | 33.272 | 30.217 | +10.11% | No | No | Yes | No |

### Completion times for the misses

Each last column counts rounds with CPU last then Metal last, out of ten. Exact ties count toward neither. CPU and Metal finish are median offsets in ms from caller start. Post is the median time from the later completion to return. Each timing cell lists the rule first, then its faster original control. A zero Metal finish means no GPU cases.

| Session | Batch | Fit | Rule | Control | Rule last | Control last | CPU finish | Metal finish | Post |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | S672-13 | 110201 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 6.087 / 6.899 | 8.767 / 2.801 | 0.499 / 0.467 |
| First | S672-13 | 110202 | Switch640 | FixedAxes | 1 / 9 | 3 / 7 | 7.502 / 7.490 | 9.569 / 8.453 | 0.555 / 0.517 |
| First | S672-13 | 110203 | Switch640 | Flex8 | 2 / 8 | 10 / 0 | 6.872 / 7.903 | 8.894 / 2.840 | 0.511 / 0.507 |
| First | S416-7 | 110205 | Switch640 | FixedAxes | 10 / 0 | 2 / 8 | 10.039 / 7.832 | 4.616 / 8.306 | 0.538 / 0.493 |
| First | S672-13 | 110201 | Direct256 | Flex8 | 0 / 10 | 10 / 0 | 6.041 / 6.899 | 8.992 / 2.801 | 0.485 / 0.467 |
| First | S576-10 | 110202 | Direct256 | FixedAxes | 10 / 0 | 1 / 9 | 7.816 / 6.315 | 3.007 / 6.969 | 0.523 / 0.550 |
| First | S383-5 | 110205 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 13.183 / 10.623 | 4.657 / 9.728 | 0.661 / 0.569 |
| First | S639-11 | 110205 | Direct256 | FixedAxes | 10 / 0 | 8 / 2 | 10.712 / 9.395 | 3.477 / 8.328 | 0.536 / 0.570 |
| First | S384-6 | 110206 | Direct256 | FixedAxes | 10 / 0 | 2 / 8 | 8.254 / 6.849 | 3.630 / 7.083 | 0.467 / 0.459 |
| First | S512-9 | 110206 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 9.197 / 7.549 | 3.113 / 8.042 | 0.542 / 0.505 |
| Second | S512-9 | 110208 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.381 / 6.114 | 7.200 / 2.831 | 0.452 / 0.417 |
| Second | S512-9 | 110207 | Switch640 | Flex8 | 1 / 9 | 10 / 0 | 5.089 / 5.758 | 6.848 / 2.875 | 0.452 / 0.449 |
| Second | S512-9 | 110206 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.010 / 5.663 | 6.660 / 2.602 | 0.471 / 0.430 |
| Second | S512-9 | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.249 / 5.973 | 6.904 / 2.836 | 0.453 / 0.430 |
| Second | S256-3 | 110204 | Switch640 | FixedAxes | 10 / 0 | 8 / 2 | 34.273 / 30.578 | 32.093 / 30.601 | 2.379 / 2.181 |
| Second | S383-5 | 110204 | Switch640 | FixedAxes | 10 / 0 | 9 / 1 | 76.114 / 43.123 | 34.676 / 42.491 | 3.257 / 2.577 |
| Second | S736-15 | 110204 | Switch640 | FixedAxes | 9 / 1 | 9 / 1 | 19.516 / 16.449 | 12.226 / 10.877 | 0.684 / 0.704 |
| Second | S416-7 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 11.461 / 9.896 | 3.426 / 7.698 | 0.663 / 0.666 |
| Second | S320-4 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 11.896 / 9.596 | 3.703 / 7.667 | 0.672 / 0.687 |
| Second | S704-14 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 61.525 / 55.439 | 52.408 / 46.464 | 2.781 / 2.823 |
| Second | S160-1 | 110204 | Switch640 | FixedAxes | 10 / 0 | 7 / 3 | 38.759 / 32.259 | 22.448 / 32.634 | 2.240 / 2.325 |
| Second | S384-6 | 110204 | Switch640 | FixedAxes | 9 / 1 | 10 / 0 | 130.000 / 77.347 | 33.458 / 43.558 | 2.389 / 3.195 |
| Second | S383-5 | 110203 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 13.296 / 10.378 | 3.332 / 7.452 | 0.685 / 0.678 |
| Second | S192-2 | 110203 | Switch640 | Flex8 | 10 / 0 | 10 / 0 | 35.028 / 29.042 | 28.691 / 27.828 | 2.142 / 2.148 |
| Second | S416-7 | 110203 | Switch640 | FixedAxes | 10 / 0 | 6 / 4 | 45.486 / 30.902 | 33.717 / 36.894 | 2.832 / 2.703 |
| Second | S640-12 | 110203 | Switch640 | FixedAxes | 8 / 2 | 10 / 0 | 13.292 / 11.827 | 13.946 / 8.916 | 0.681 / 0.623 |
| Second | S384-6 | 110203 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 41.475 / 36.803 | 30.860 / 34.234 | 2.202 / 2.318 |
| Second | S256-3 | 110203 | Switch640 | FixedAxes | 10 / 0 | 6 / 4 | 8.785 / 7.217 | 3.091 / 7.165 | 0.583 / 0.573 |
| Second | S448-8 | 110203 | Switch640 | FixedAxes | 10 / 0 | 9 / 1 | 14.993 / 13.207 | 5.125 / 9.689 | 0.730 / 0.731 |
| Second | S192-2 | 110202 | Switch640 | FixedAxes | 10 / 0 | 7 / 3 | 28.006 / 22.317 | 25.559 / 23.455 | 2.184 / 2.171 |
| Second | S416-7 | 110202 | Switch640 | FixedAxes | 10 / 0 | 9 / 1 | 36.195 / 30.427 | 31.347 / 30.089 | 2.215 / 2.199 |
| Second | S384-6 | 110202 | Switch640 | FixedAxes | 10 / 0 | 8 / 2 | 63.886 / 49.573 | 44.929 / 47.068 | 3.052 / 3.054 |
| Second | S448-8 | 110202 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 10.249 / 8.601 | 3.278 / 7.221 | 0.612 / 0.602 |
| Second | S416-7 | 110201 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 39.395 / 31.987 | 31.570 / 30.749 | 2.082 / 2.131 |
| Second | S160-1 | 110201 | Switch640 | FixedAxes | 10 / 0 | 3 / 7 | 8.911 / 7.288 | 3.198 / 7.379 | 0.595 / 0.597 |
| Second | S384-6 | 110201 | Switch640 | FixedAxes | 10 / 0 | 8 / 2 | 8.904 / 7.684 | 3.368 / 7.382 | 0.565 / 0.558 |
| Second | S448-8 | 110201 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 10.576 / 9.144 | 3.280 / 7.258 | 0.567 / 0.568 |
| Second | S672-13 | 110201 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 19.568 / 14.391 | 16.045 / 10.290 | 0.776 / 0.775 |
| Second | S192-2 | 110201 | Switch640 | FixedAxes | 9 / 1 | 10 / 0 | 32.679 / 27.789 | 31.513 / 25.760 | 2.699 / 2.624 |
| Second | S256-3 | 110204 | Direct256 | FixedAxes | 10 / 0 | 8 / 2 | 38.719 / 30.578 | 31.717 / 30.601 | 2.373 / 2.181 |
| Second | S383-5 | 110204 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 52.316 / 43.123 | 32.375 / 42.491 | 2.488 / 2.577 |
| Second | S576-10 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 16.237 / 14.051 | 4.021 / 9.026 | 0.747 / 0.732 |
| Second | S736-15 | 110204 | Direct256 | FixedAxes | 9 / 1 | 9 / 1 | 18.151 / 16.449 | 17.229 / 10.877 | 0.757 / 0.704 |
| Second | S416-7 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 11.237 / 9.896 | 3.353 / 7.698 | 0.667 / 0.666 |
| Second | S640-12 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 115.891 / 62.641 | 41.914 / 58.787 | 3.473 / 3.202 |
| Second | S320-4 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 11.942 / 9.596 | 3.550 / 7.667 | 0.748 / 0.687 |
| Second | S704-14 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 61.720 / 55.439 | 53.013 / 46.464 | 2.543 / 2.823 |
| Second | S160-1 | 110204 | Direct256 | FixedAxes | 10 / 0 | 7 / 3 | 38.561 / 32.259 | 16.596 / 32.634 | 2.369 / 2.325 |
| Second | S383-5 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 12.467 / 10.378 | 6.971 / 7.452 | 0.670 / 0.678 |
| Second | S576-10 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 77.557 / 59.796 | 24.790 / 35.801 | 2.999 / 3.031 |
| Second | S192-2 | 110203 | Direct256 | Flex8 | 10 / 0 | 10 / 0 | 35.601 / 29.042 | 31.424 / 27.828 | 2.110 / 2.148 |
| Second | S416-7 | 110203 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 45.462 / 30.902 | 35.926 / 36.894 | 2.793 / 2.703 |
| Second | S640-12 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 13.048 / 11.827 | 9.120 / 8.916 | 0.686 / 0.623 |
| Second | S512-9 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 12.668 / 11.056 | 3.320 / 7.456 | 0.693 / 0.664 |
| Second | S384-6 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 47.155 / 36.803 | 31.492 / 34.234 | 2.177 / 2.318 |
| Second | S639-11 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 15.771 / 13.335 | 3.222 / 7.450 | 0.712 / 0.730 |
| Second | S256-3 | 110203 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 8.616 / 7.217 | 3.053 / 7.165 | 0.541 / 0.573 |
| Second | S448-8 | 110203 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 16.374 / 13.207 | 6.294 / 9.689 | 0.724 / 0.731 |
| Second | S576-10 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 14.617 / 11.737 | 4.095 / 7.778 | 0.720 / 0.705 |
| Second | S736-15 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 47.328 / 41.528 | 43.527 / 38.757 | 2.310 / 2.270 |
| Second | S192-2 | 110202 | Direct256 | FixedAxes | 10 / 0 | 7 / 3 | 28.278 / 22.317 | 25.455 / 23.455 | 2.231 / 2.171 |
| Second | S416-7 | 110202 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 35.095 / 30.427 | 31.507 / 30.089 | 2.196 / 2.199 |
| Second | S512-9 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 10.797 / 9.420 | 3.218 / 7.053 | 0.605 / 0.604 |
| Second | S384-6 | 110202 | Direct256 | FixedAxes | 10 / 0 | 8 / 2 | 65.559 / 49.573 | 41.589 / 47.068 | 2.900 / 3.054 |
| Second | S639-11 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 12.519 / 10.736 | 3.088 / 7.589 | 0.664 / 0.659 |
| Second | S448-8 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 10.211 / 8.601 | 3.295 / 7.221 | 0.611 / 0.602 |
| Second | S383-5 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 12.396 / 11.167 | 3.470 / 7.636 | 0.709 / 0.707 |
| Second | S416-7 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 36.444 / 31.987 | 31.171 / 30.749 | 2.160 / 2.131 |
| Second | S512-9 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 12.916 / 10.303 | 3.677 / 7.355 | 0.650 / 0.621 |
| Second | S160-1 | 110201 | Direct256 | FixedAxes | 9 / 1 | 3 / 7 | 8.815 / 7.288 | 3.222 / 7.379 | 0.584 / 0.597 |
| Second | S384-6 | 110201 | Direct256 | FixedAxes | 10 / 0 | 8 / 2 | 8.940 / 7.684 | 3.315 / 7.382 | 0.569 / 0.558 |
| Second | S639-11 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 16.265 / 13.582 | 3.354 / 7.811 | 0.724 / 0.706 |
| Second | S448-8 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 10.486 / 9.144 | 3.181 / 7.258 | 0.574 / 0.568 |
| Second | S672-13 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 17.090 / 14.391 | 10.439 / 10.290 | 0.767 / 0.775 |
| Second | S576-10 | 110201 | Direct256 | Flex8 | 10 / 0 | 10 / 0 | 75.329 / 56.698 | 31.027 / 32.217 | 2.623 / 2.343 |
| Second | S192-2 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 30.741 / 27.789 | 25.612 / 25.760 | 2.614 / 2.624 |

## Transfer

### Caller means

| Session | Batch | Q | L | GPU counts | Flex8 | FixedAxes | Direct256 | Switch640 | DirectRepeat | SwitchRepeat | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Pure slalom | 0 | 2048 | 256 / 256 | 17.685 | 15.681 | 15.801 | 15.898 | 15.905 | 16.033 | 8 / 8 / 8 / 8 |
| First | Half forks | 0 | 1024 | 256 / 256 | 11.273 | 10.670 | 10.445 | 10.553 | 10.475 | 10.223 | 7 / 7 / 7 / 7 |
| First | Low 64 | 63 | 1792 | 256 / 256 | 15.611 | 14.289 | 14.414 | 14.185 | 14.385 | 14.336 | 8 / 8 / 8 / 8 |
| First | Low 192 | 192 | 576 | 192 / 192 | 7.937 | 8.534 | 8.106 | 8.161 | 8.110 | 7.963 | 8 / 7 / 8 / 8 |
| First | Edge 255 | 255 | 1791 | 256 / 256 | 14.964 | 14.820 | 14.854 | 14.848 | 15.033 | 15.037 | 8 / 7 / 7 / 7 |
| First | Edge 256 | 256 | 1792 | 256 / 256 | 13.802 | 13.697 | 13.902 | 13.750 | 13.622 | 13.869 | 8 / 8 / 8 / 8 |
| First | Islands 448 | 447 | 1248 | 384 / 384 | 9.823 | 10.187 | 9.850 | 9.952 | 9.939 | 9.951 | 8 / 8 / 8 / 8 |
| First | Balanced | 1021 | 1536 | 512 / 512 | 9.429 | 10.356 | 9.317 | 9.307 | 9.395 | 9.351 | 8 / 8 / 8 / 8 |
| Second | Pure slalom | 0 | 2048 | 256 / 256 | 22.106 | 20.446 | 21.072 | 21.947 | 20.428 | 20.891 | 8 / 7 / 7 / 7 |
| Second | Half forks | 0 | 1024 | 256 / 256 | 13.338 | 12.394 | 13.194 | 12.825 | 13.429 | 13.100 | 3 / 5 / 4 / 4 |
| Second | Low 64 | 64 | 1792 | 256 / 256 | 36.258 | 31.932 | 32.388 | 34.422 | 34.201 | 31.497 | 7 / 6 / 7 / 8 |
| Second | Low 192 | 191 | 576 | 128 / 128 | 19.691 | 18.595 | 19.623 | 20.024 | 18.708 | 20.064 | 4 / 4 / 8 / 6 |
| Second | Edge 255 | 255 | 1791 | 256 / 256 | 27.379 | 28.100 | 25.679 | 27.546 | 30.607 | 29.500 | 8 / 7 / 7 / 7 |
| Second | Edge 256 | 256 | 1792 | 256 / 256 | 29.374 | 33.020 | 36.038 | 34.341 | 39.598 | 35.060 | 7 / 7 / 7 / 7 |
| Second | Islands 448 | 448 | 1248 | 448 / 448 | 23.034 | 23.759 | 22.649 | 20.720 | 21.768 | 22.311 | 7 / 8 / 8 / 7 |
| Second | Balanced | 1024 | 1536 | 512 / 512 | 12.046 | 13.460 | 11.871 | 12.276 | 11.862 | 12.611 | 7 / 7 / 8 / 7 |

### Earlier switch against the corresponding direct call

Savings are relative to Direct256 or DirectRepeat. Parentheses count strictly faster pairs. The final four columns report mean device time in milliseconds, which overlaps CPU work.

| Session | Batch | Switch vs Direct | Repeat vs repeat | Direct GPU | Switch GPU | DirectRepeat GPU | SwitchRepeat GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Pure slalom | -0.61% (4/8) | -0.80% (5/8) | 7.838 | 7.618 | 7.854 | 8.032 |
| First | Half forks | -1.03% (3/8) | +2.40% (6/8) | 7.862 | 7.751 | 7.831 | 7.665 |
| First | Low 64 | +1.59% (5/8) | +0.34% (5/8) | 7.974 | 7.741 | 8.218 | 8.083 |
| First | Low 192 | -0.69% (3/8) | +1.82% (5/8) | 2.960 | 2.969 | 2.722 | 2.963 |
| First | Edge 255 | +0.04% (4/8) | -0.03% (3/8) | 5.111 | 5.167 | 5.085 | 5.092 |
| First | Edge 256 | +1.09% (5/8) | -1.81% (3/8) | 3.203 | 3.047 | 3.180 | 3.135 |
| First | Islands 448 | -1.04% (4/8) | -0.13% (5/8) | 4.206 | 4.124 | 4.207 | 4.228 |
| First | Balanced | +0.11% (4/8) | +0.48% (4/8) | 5.082 | 5.026 | 4.850 | 4.880 |
| Second | Pure slalom | -4.15% (3/8) | -2.26% (2/8) | 9.233 | 8.458 | 7.874 | 7.893 |
| Second | Half forks | +2.80% (4/8) | +2.45% (5/8) | 7.971 | 7.963 | 7.964 | 7.967 |
| Second | Low 64 | -6.28% (4/8) | +7.91% (5/8) | 10.651 | 10.703 | 10.449 | 10.476 |
| Second | Low 192 | -2.04% (4/8) | -7.25% (1/8) | 2.316 | 2.606 | 2.059 | 2.124 |
| Second | Edge 255 | -7.27% (3/8) | +3.62% (6/8) | 6.670 | 7.067 | 7.527 | 7.412 |
| Second | Edge 256 | +4.71% (5/8) | +11.46% (4/8) | 3.928 | 3.882 | 4.185 | 3.973 |
| Second | Islands 448 | +8.52% (5/8) | -2.49% (3/8) | 7.497 | 7.491 | 7.429 | 6.593 |
| Second | Balanced | -3.41% (2/8) | -6.31% (2/8) | 5.399 | 5.404 | 5.398 | 5.401 |

### Every miss

Same order compares both CPU and GPU assignments. The next columns mark misses of the original against the faster repeated control, of the repeated candidate against the faster original control, and of both candidates against both sets of controls.

| Session | Batch | Fit | Rule | Control | GPU counts | Rule ms | Control ms | Excess | Same order | Vs repeats | Repeat missed | All four |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Half forks | 110201 | Switch640 | Flex8 | 256 / 0 | 9.894 | 8.730 | +13.34% | No | Yes | Yes | Yes |
| First | Edge 255 | 110203 | Switch640 | FixedAxes | 256 / 256 | 17.149 | 15.308 | +12.02% | Yes | No | Yes | No |
| First | Low 192 | 110206 | Switch640 | Flex8 | 192 / 192 | 8.882 | 7.934 | +11.95% | Yes | Yes | No | No |
| First | Half forks | 110201 | Direct256 | Flex8 | 256 / 0 | 9.844 | 8.730 | +12.76% | No | Yes | Yes | Yes |
| Second | Half forks | 110207 | Switch640 | Flex8 | 256 / 0 | 9.522 | 8.333 | +14.28% | No | Yes | Yes | Yes |
| Second | Half forks | 110205 | Switch640 | Flex8 | 256 / 0 | 10.095 | 8.681 | +16.29% | No | Yes | Yes | Yes |
| Second | Low 192 | 110204 | Switch640 | Flex8 | 128 / 128 | 20.072 | 17.847 | +12.47% | Yes | Yes | No | No |
| Second | Pure slalom | 110204 | Switch640 | FixedAxes | 256 / 256 | 43.228 | 32.658 | +32.36% | Yes | Yes | Yes | No |
| Second | Edge 256 | 110204 | Switch640 | Flex8 | 256 / 256 | 159.169 | 121.171 | +31.36% | Yes | Yes | Yes | Yes |
| Second | Low 64 | 110204 | Switch640 | FixedAxes | 256 / 256 | 32.697 | 27.972 | +16.89% | Yes | Yes | No | No |
| Second | Low 192 | 110203 | Switch640 | FixedAxes | 128 / 256 | 40.537 | 33.390 | +21.41% | No | Yes | Yes | Yes |
| Second | Balanced | 110203 | Switch640 | Flex8 | 512 / 512 | 19.351 | 16.639 | +16.30% | Yes | No | Yes | No |
| Second | Edge 255 | 110203 | Switch640 | Flex8 | 256 / 192 | 61.725 | 50.396 | +22.48% | No | Yes | Yes | Yes |
| Second | Low 192 | 110202 | Switch640 | FixedAxes | 128 / 256 | 36.209 | 32.454 | +11.57% | No | Yes | No | No |
| Second | Low 64 | 110202 | Switch640 | FixedAxes | 256 / 256 | 82.123 | 69.435 | +18.27% | Yes | Yes | No | No |
| Second | Half forks | 110201 | Switch640 | FixedAxes | 256 / 256 | 20.652 | 18.071 | +14.28% | Yes | No | Yes | No |
| Second | Low 192 | 110201 | Switch640 | FixedAxes | 128 / 256 | 39.535 | 34.007 | +16.25% | No | Yes | Yes | Yes |
| Second | Half forks | 110207 | Direct256 | Flex8 | 256 / 0 | 9.667 | 8.333 | +16.02% | No | Yes | Yes | Yes |
| Second | Half forks | 110206 | Direct256 | Flex8 | 256 / 0 | 10.035 | 8.891 | +12.87% | No | No | Yes | No |
| Second | Half forks | 110205 | Direct256 | Flex8 | 256 / 0 | 10.027 | 8.681 | +15.51% | No | Yes | Yes | Yes |
| Second | Half forks | 110204 | Direct256 | FixedAxes | 256 / 256 | 12.025 | 10.926 | +10.05% | Yes | Yes | No | No |
| Second | Low 192 | 110204 | Direct256 | Flex8 | 128 / 128 | 20.057 | 17.847 | +12.39% | Yes | Yes | No | No |
| Second | Edge 256 | 110204 | Direct256 | Flex8 | 256 / 256 | 174.677 | 121.171 | +44.16% | Yes | Yes | Yes | Yes |
| Second | Low 192 | 110203 | Direct256 | FixedAxes | 128 / 256 | 37.232 | 33.390 | +11.51% | No | No | No | No |
| Second | Balanced | 110203 | Direct256 | Flex8 | 512 / 512 | 18.830 | 16.639 | +13.17% | Yes | No | No | No |
| Second | Low 192 | 110202 | Direct256 | FixedAxes | 128 / 256 | 37.154 | 32.454 | +14.48% | No | Yes | No | No |
| Second | Low 64 | 110202 | Direct256 | FixedAxes | 256 / 256 | 81.494 | 69.435 | +17.37% | Yes | Yes | Yes | Yes |
| Second | Islands 448 | 110202 | Direct256 | Flex8 | 448 / 448 | 60.083 | 50.847 | +18.17% | Yes | Yes | No | No |
| Second | Half forks | 110201 | Direct256 | FixedAxes | 256 / 256 | 22.087 | 18.071 | +22.22% | Yes | No | Yes | No |
| Second | Low 192 | 110201 | Direct256 | FixedAxes | 128 / 256 | 38.619 | 34.007 | +13.56% | No | No | No | No |

### Completion times for the misses

Each last column counts rounds with CPU last then Metal last, out of ten. Exact ties count toward neither. CPU and Metal finish are median offsets in ms from caller start. Post is the median time from the later completion to return. Each timing cell lists the rule first, then its faster original control. A zero Metal finish means no GPU cases.

| Session | Batch | Fit | Rule | Control | Rule last | Control last | CPU finish | Metal finish | Post |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | Half forks | 110201 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 6.915 / 8.279 | 9.395 / 0.000 | 0.493 / 0.452 |
| First | Edge 255 | 110203 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 16.673 / 14.809 | 7.675 / 7.426 | 0.502 / 0.519 |
| First | Low 192 | 110206 | Switch640 | Flex8 | 10 / 0 | 10 / 0 | 8.386 / 7.427 | 5.887 / 5.037 | 0.506 / 0.485 |
| First | Half forks | 110201 | Direct256 | Flex8 | 0 / 10 | 10 / 0 | 6.904 / 8.279 | 9.345 / 0.000 | 0.511 / 0.452 |
| Second | Half forks | 110207 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 6.616 / 7.892 | 9.027 / 0.000 | 0.518 / 0.429 |
| Second | Half forks | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 6.929 / 8.263 | 9.631 / 0.000 | 0.505 / 0.418 |
| Second | Low 192 | 110204 | Switch640 | Flex8 | 9 / 1 | 10 / 0 | 17.172 / 16.887 | 8.998 / 5.630 | 0.772 / 0.799 |
| Second | Pure slalom | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 42.362 / 31.981 | 18.110 / 13.374 | 0.792 / 0.700 |
| Second | Edge 256 | 110204 | Switch640 | Flex8 | 10 / 0 | 10 / 0 | 154.514 / 118.234 | 46.430 / 43.106 | 2.708 / 2.924 |
| Second | Low 64 | 110204 | Switch640 | FixedAxes | 9 / 1 | 9 / 1 | 27.810 / 27.270 | 19.729 / 16.140 | 0.711 / 0.666 |
| Second | Low 192 | 110203 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 38.362 / 31.169 | 31.994 / 30.428 | 2.218 / 2.294 |
| Second | Balanced | 110203 | Switch640 | Flex8 | 10 / 0 | 9 / 1 | 18.541 / 15.851 | 12.664 / 9.501 | 0.732 / 0.751 |
| Second | Edge 255 | 110203 | Switch640 | Flex8 | 10 / 0 | 10 / 0 | 60.228 / 48.920 | 22.875 / 15.825 | 1.515 / 1.535 |
| Second | Low 192 | 110202 | Switch640 | FixedAxes | 10 / 0 | 9 / 1 | 34.029 / 30.254 | 30.652 / 29.650 | 2.178 / 2.193 |
| Second | Low 64 | 110202 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 80.298 / 67.809 | 51.244 / 54.190 | 2.202 / 2.081 |
| Second | Half forks | 110201 | Switch640 | FixedAxes | 10 / 0 | 8 / 2 | 19.840 / 17.184 | 13.182 / 11.749 | 0.760 / 0.748 |
| Second | Low 192 | 110201 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 37.258 / 31.750 | 33.013 / 31.303 | 2.166 / 2.178 |
| Second | Half forks | 110207 | Direct256 | Flex8 | 0 / 10 | 10 / 0 | 6.644 / 7.892 | 9.138 / 0.000 | 0.508 / 0.429 |
| Second | Half forks | 110206 | Direct256 | Flex8 | 0 / 10 | 10 / 0 | 7.029 / 8.431 | 9.462 / 0.000 | 0.572 / 0.566 |
| Second | Half forks | 110205 | Direct256 | Flex8 | 0 / 10 | 10 / 0 | 6.905 / 8.263 | 9.526 / 0.000 | 0.501 / 0.418 |
| Second | Half forks | 110204 | Direct256 | FixedAxes | 3 / 7 | 3 / 7 | 9.519 / 9.476 | 10.923 / 10.088 | 0.500 / 0.470 |
| Second | Low 192 | 110204 | Direct256 | Flex8 | 10 / 0 | 10 / 0 | 18.909 / 16.887 | 5.505 / 5.630 | 0.821 / 0.799 |
| Second | Edge 256 | 110204 | Direct256 | Flex8 | 10 / 0 | 10 / 0 | 169.456 / 118.234 | 40.714 / 43.106 | 3.655 / 2.924 |
| Second | Low 192 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 34.766 / 31.169 | 30.827 / 30.428 | 2.276 / 2.294 |
| Second | Balanced | 110203 | Direct256 | Flex8 | 9 / 1 | 9 / 1 | 17.999 / 15.851 | 14.139 / 9.501 | 0.768 / 0.751 |
| Second | Low 192 | 110202 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 34.989 / 30.254 | 31.886 / 29.650 | 2.186 / 2.193 |
| Second | Low 64 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 79.140 / 67.809 | 54.274 / 54.190 | 2.264 / 2.081 |
| Second | Islands 448 | 110202 | Direct256 | Flex8 | 10 / 0 | 10 / 0 | 57.436 / 48.267 | 53.000 / 45.208 | 2.647 / 2.518 |
| Second | Half forks | 110201 | Direct256 | FixedAxes | 9 / 1 | 8 / 2 | 21.132 / 17.184 | 15.906 / 11.749 | 0.743 / 0.748 |
| Second | Low 192 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 36.108 / 31.750 | 31.527 / 31.303 | 2.219 / 2.178 |

## Boundary

### Caller means

| Session | Batch | Q | L | GPU counts | Flex8 | FixedAxes | Direct256 | Switch640 | DirectRepeat | SwitchRepeat | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Q127-511 | 127 | 639 | 64 / 64 | 9.044 | 8.561 | 8.904 | 9.011 | 9.142 | 8.983 | 8 / 6 / 6 / 8 |
| First | Q127-512a | 127 | 640 | 64 / 256 | 8.034 | 8.111 | 7.903 | 7.876 | 8.044 | 8.228 | 8 / 8 / 8 / 7 |
| First | Q127-512b | 127 | 640 | 64 / 256 | 8.123 | 7.984 | 8.149 | 7.826 | 8.195 | 8.008 | 8 / 8 / 7 / 8 |
| First | Q127-513 | 127 | 641 | 64 / 256 | 9.283 | 8.401 | 9.206 | 8.600 | 9.234 | 8.735 | 6 / 8 / 4 / 7 |
| First | Q128-511 | 128 | 639 | 128 / 128 | 7.997 | 8.221 | 7.928 | 8.040 | 8.036 | 7.925 | 7 / 7 / 8 / 7 |
| First | Q128-512a | 128 | 640 | 128 / 256 | 8.458 | 8.430 | 8.625 | 8.141 | 8.613 | 8.209 | 6 / 7 / 7 / 7 |
| First | Q128-512b | 128 | 640 | 128 / 256 | 8.197 | 8.056 | 8.383 | 8.184 | 8.317 | 8.348 | 7 / 8 / 7 / 5 |
| First | Q128-513 | 128 | 641 | 128 / 256 | 7.662 | 7.912 | 7.747 | 7.833 | 7.621 | 7.909 | 8 / 7 / 8 / 7 |
| Second | Q127-511 | 127 | 639 | 64 / 64 | 17.113 | 15.744 | 17.208 | 16.925 | 16.885 | 17.489 | 4 / 4 / 4 / 4 |
| Second | Q127-512a | 127 | 640 | 64 / 256 | 11.945 | 11.245 | 11.995 | 11.393 | 12.069 | 11.220 | 5 / 4 / 5 / 4 |
| Second | Q127-512b | 127 | 640 | 64 / 256 | 15.086 | 13.054 | 14.217 | 13.178 | 14.439 | 13.535 | 5 / 5 / 5 / 4 |
| Second | Q127-513 | 127 | 641 | 64 / 256 | 26.376 | 23.008 | 25.447 | 25.067 | 27.244 | 23.721 | 4 / 4 / 4 / 3 |
| Second | Q128-511 | 128 | 639 | 128 / 128 | 15.689 | 13.634 | 14.818 | 14.928 | 15.464 | 14.304 | 4 / 4 / 4 / 5 |
| Second | Q128-512a | 128 | 640 | 128 / 256 | 13.036 | 13.744 | 13.705 | 11.725 | 12.919 | 11.394 | 5 / 3 / 6 / 4 |
| Second | Q128-512b | 128 | 640 | 128 / 256 | 8.789 | 8.660 | 8.810 | 8.767 | 8.687 | 8.707 | 6 / 5 / 5 / 4 |
| Second | Q128-513 | 128 | 641 | 128 / 256 | 22.542 | 21.342 | 22.847 | 21.056 | 21.062 | 20.981 | 5 / 4 / 7 / 3 |

### Earlier switch against the corresponding direct call

Savings are relative to Direct256 or DirectRepeat. Parentheses count strictly faster pairs. The final four columns report mean device time in milliseconds, which overlaps CPU work.

| Session | Batch | Switch vs Direct | Repeat vs repeat | Direct GPU | Switch GPU | DirectRepeat GPU | SwitchRepeat GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Q127-511 | -1.20% (3/8) | +1.74% (5/8) | 1.402 | 1.416 | 1.397 | 1.407 |
| First | Q127-512a | +0.34% (4/8) | -2.29% (4/8) | 1.552 | 5.758 | 1.543 | 5.918 |
| First | Q127-512b | +3.96% (6/8) | +2.28% (7/8) | 1.393 | 5.669 | 1.398 | 5.815 |
| First | Q127-513 | +6.59% (7/8) | +5.40% (6/8) | 1.346 | 5.991 | 1.340 | 6.034 |
| First | Q128-511 | -1.41% (3/8) | +1.38% (4/8) | 1.622 | 1.641 | 1.629 | 1.632 |
| First | Q128-512a | +5.62% (7/8) | +4.68% (6/8) | 1.539 | 5.822 | 1.554 | 5.980 |
| First | Q128-512b | +2.37% (4/8) | -0.37% (3/8) | 1.389 | 5.803 | 1.374 | 5.656 |
| First | Q128-513 | -1.10% (5/8) | -3.78% (2/8) | 1.360 | 5.713 | 1.355 | 5.739 |
| Second | Q127-511 | +1.65% (4/8) | -3.58% (2/8) | 2.136 | 1.831 | 2.054 | 1.576 |
| Second | Q127-512a | +5.02% (3/8) | +7.04% (3/8) | 1.465 | 5.697 | 1.423 | 5.851 |
| Second | Q127-512b | +7.31% (4/8) | +6.26% (4/8) | 1.491 | 5.936 | 1.471 | 6.238 |
| Second | Q127-513 | +1.49% (3/8) | +12.93% (4/8) | 2.223 | 9.195 | 2.532 | 7.654 |
| Second | Q128-511 | -0.75% (5/8) | +7.50% (5/8) | 2.171 | 2.172 | 2.172 | 2.171 |
| Second | Q128-512a | +14.44% (4/8) | +11.81% (4/8) | 1.379 | 5.530 | 1.386 | 5.504 |
| Second | Q128-512b | +0.48% (4/8) | -0.24% (4/8) | 1.394 | 5.370 | 1.394 | 5.342 |
| Second | Q128-513 | +7.84% (4/8) | +0.38% (3/8) | 2.047 | 7.023 | 2.177 | 8.181 |

### Every miss

Same order compares both CPU and GPU assignments. The next columns mark misses of the original against the faster repeated control, of the repeated candidate against the faster original control, and of both candidates against both sets of controls.

| Session | Batch | Fit | Rule | Control | GPU counts | Rule ms | Control ms | Excess | Same order | Vs repeats | Repeat missed | All four |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Q128-513 | 110203 | Switch640 | Flex8 | 256 / 128 | 7.343 | 6.549 | +12.12% | No | Yes | Yes | Yes |
| First | Q128-512a | 110203 | Switch640 | Flex8 | 256 / 128 | 8.051 | 7.004 | +14.95% | No | Yes | Yes | Yes |
| First | Q127-511 | 110204 | Switch640 | FixedAxes | 64 / 256 | 12.180 | 11.043 | +10.29% | No | No | No | No |
| First | Q128-511 | 110204 | Switch640 | FixedAxes | 128 / 256 | 9.371 | 8.519 | +10.00% | No | No | Yes | No |
| First | Q127-511 | 110208 | Switch640 | FixedAxes | 64 / 256 | 9.427 | 8.370 | +12.63% | No | Yes | No | No |
| First | Q127-513 | 110201 | Direct256 | FixedAxes | 64 / 256 | 9.226 | 8.167 | +12.96% | No | No | Yes | No |
| First | Q128-512a | 110202 | Direct256 | FixedAxes | 128 / 256 | 9.846 | 8.768 | +12.30% | No | No | Yes | No |
| First | Q128-511 | 110204 | Direct256 | FixedAxes | 128 / 256 | 9.459 | 8.519 | +11.04% | No | No | No | No |
| First | Q128-512b | 110205 | Direct256 | FixedAxes | 128 / 256 | 10.415 | 8.722 | +19.41% | No | Yes | Yes | No |
| First | Q128-512a | 110207 | Direct256 | FixedAxes | 128 / 256 | 8.874 | 8.038 | +10.39% | No | Yes | No | No |
| First | Q127-513 | 110208 | Direct256 | FixedAxes | 64 / 256 | 10.886 | 8.612 | +26.40% | No | Yes | Yes | No |
| Second | Q128-512a | 110208 | Switch640 | Flex8 | 256 / 128 | 7.603 | 6.540 | +16.26% | No | Yes | Yes | Yes |
| Second | Q127-512b | 110208 | Switch640 | Flex8 | 256 / 64 | 7.616 | 6.890 | +10.54% | No | Yes | No | No |
| Second | Q128-513 | 110208 | Switch640 | Flex8 | 256 / 128 | 7.667 | 6.628 | +15.68% | No | Yes | Yes | Yes |
| Second | Q127-512a | 110208 | Switch640 | Flex8 | 256 / 64 | 7.659 | 6.856 | +11.71% | No | Yes | Yes | No |
| Second | Q128-512b | 110208 | Switch640 | Flex8 | 256 / 128 | 7.582 | 6.623 | +14.48% | No | Yes | Yes | Yes |
| Second | Q128-512a | 110207 | Switch640 | Flex8 | 256 / 128 | 7.080 | 6.197 | +14.23% | No | Yes | Yes | Yes |
| Second | Q128-513 | 110207 | Switch640 | Flex8 | 256 / 128 | 7.174 | 6.169 | +16.28% | No | Yes | Yes | Yes |
| Second | Q127-512a | 110207 | Switch640 | Flex8 | 256 / 64 | 7.254 | 6.437 | +12.70% | No | Yes | Yes | Yes |
| Second | Q128-512b | 110207 | Switch640 | Flex8 | 256 / 128 | 7.067 | 6.165 | +14.63% | No | Yes | Yes | Yes |
| Second | Q127-513 | 110207 | Switch640 | Flex8 | 256 / 64 | 7.284 | 6.441 | +13.09% | No | Yes | Yes | Yes |
| Second | Q127-512b | 110206 | Switch640 | Flex8 | 256 / 64 | 7.065 | 6.359 | +11.10% | No | Yes | Yes | Yes |
| Second | Q128-513 | 110206 | Switch640 | Flex8 | 256 / 128 | 7.179 | 6.087 | +17.94% | No | Yes | Yes | Yes |
| Second | Q127-512a | 110206 | Switch640 | Flex8 | 256 / 64 | 7.167 | 6.292 | +13.90% | No | Yes | Yes | Yes |
| Second | Q127-513 | 110206 | Switch640 | Flex8 | 256 / 64 | 7.155 | 6.490 | +10.24% | No | Yes | Yes | Yes |
| Second | Q128-512a | 110206 | Switch640 | Flex8 | 256 / 128 | 7.216 | 6.106 | +18.18% | No | Yes | Yes | Yes |
| Second | Q127-512a | 110205 | Switch640 | Flex8 | 256 / 64 | 7.448 | 6.597 | +12.91% | No | Yes | Yes | Yes |
| Second | Q128-512b | 110205 | Switch640 | Flex8 | 256 / 128 | 7.494 | 6.367 | +17.70% | No | Yes | Yes | Yes |
| Second | Q127-513 | 110205 | Switch640 | Flex8 | 256 / 64 | 7.531 | 6.633 | +13.55% | No | Yes | Yes | Yes |
| Second | Q128-512a | 110205 | Switch640 | Flex8 | 256 / 128 | 7.457 | 6.387 | +16.76% | No | Yes | Yes | Yes |
| Second | Q127-512b | 110205 | Switch640 | Flex8 | 256 / 64 | 7.621 | 6.631 | +14.93% | No | Yes | Yes | Yes |
| Second | Q128-513 | 110205 | Switch640 | Flex8 | 256 / 128 | 7.751 | 6.497 | +19.30% | No | Yes | Yes | Yes |
| Second | Q127-513 | 110204 | Switch640 | FixedAxes | 256 / 256 | 53.856 | 42.431 | +26.93% | Yes | Yes | Yes | Yes |
| Second | Q127-511 | 110204 | Switch640 | FixedAxes | 64 / 256 | 10.299 | 8.878 | +16.00% | No | Yes | Yes | Yes |
| Second | Q128-511 | 110204 | Switch640 | FixedAxes | 128 / 256 | 14.422 | 11.793 | +22.29% | No | Yes | Yes | Yes |
| Second | Q127-511 | 110203 | Switch640 | FixedAxes | 64 / 256 | 40.847 | 36.191 | +12.87% | No | Yes | Yes | Yes |
| Second | Q128-512a | 110203 | Switch640 | FixedAxes | 256 / 256 | 16.537 | 13.135 | +25.89% | Yes | Yes | No | No |
| Second | Q128-511 | 110203 | Switch640 | FixedAxes | 128 / 256 | 12.144 | 10.553 | +15.08% | No | Yes | Yes | Yes |
| Second | Q127-511 | 110202 | Switch640 | FixedAxes | 64 / 256 | 16.567 | 14.830 | +11.71% | No | No | Yes | No |
| Second | Q128-511 | 110202 | Switch640 | FixedAxes | 128 / 256 | 55.596 | 46.517 | +19.52% | No | Yes | No | No |
| Second | Q127-511 | 110201 | Switch640 | FixedAxes | 64 / 256 | 41.028 | 36.491 | +12.43% | No | Yes | Yes | Yes |
| Second | Q128-511 | 110201 | Switch640 | FixedAxes | 128 / 256 | 12.024 | 10.753 | +11.82% | No | Yes | Yes | Yes |
| Second | Q127-513 | 110204 | Direct256 | FixedAxes | 64 / 256 | 47.651 | 42.431 | +12.30% | No | Yes | Yes | Yes |
| Second | Q127-511 | 110204 | Direct256 | FixedAxes | 64 / 256 | 10.329 | 8.878 | +16.35% | No | Yes | Yes | Yes |
| Second | Q128-512a | 110204 | Direct256 | FixedAxes | 128 / 256 | 15.366 | 13.606 | +12.93% | No | Yes | No | No |
| Second | Q127-512b | 110204 | Direct256 | FixedAxes | 64 / 256 | 45.801 | 37.463 | +22.26% | No | Yes | Yes | Yes |
| Second | Q128-511 | 110204 | Direct256 | FixedAxes | 128 / 256 | 14.456 | 11.793 | +22.57% | No | Yes | Yes | Yes |
| Second | Q128-512b | 110203 | Direct256 | FixedAxes | 128 / 256 | 12.185 | 10.283 | +18.50% | No | Yes | Yes | Yes |
| Second | Q127-513 | 110203 | Direct256 | FixedAxes | 64 / 256 | 42.136 | 38.162 | +10.42% | No | Yes | Yes | Yes |
| Second | Q127-511 | 110203 | Direct256 | FixedAxes | 64 / 256 | 41.387 | 36.191 | +14.36% | No | Yes | Yes | Yes |
| Second | Q128-512a | 110203 | Direct256 | FixedAxes | 128 / 256 | 19.119 | 13.135 | +45.56% | No | Yes | Yes | Yes |
| Second | Q127-512b | 110203 | Direct256 | FixedAxes | 64 / 256 | 12.477 | 10.568 | +18.07% | No | Yes | Yes | Yes |
| Second | Q128-513 | 110203 | Direct256 | FixedAxes | 128 / 256 | 49.047 | 42.899 | +14.33% | No | Yes | No | No |
| Second | Q128-511 | 110203 | Direct256 | FixedAxes | 128 / 256 | 11.852 | 10.553 | +12.31% | No | Yes | Yes | Yes |
| Second | Q127-512a | 110203 | Direct256 | FixedAxes | 64 / 256 | 13.830 | 12.285 | +12.58% | No | Yes | Yes | Yes |
| Second | Q127-513 | 110202 | Direct256 | FixedAxes | 64 / 256 | 39.355 | 32.505 | +21.07% | No | Yes | Yes | Yes |
| Second | Q127-511 | 110202 | Direct256 | FixedAxes | 64 / 256 | 17.091 | 14.830 | +15.25% | No | Yes | Yes | Yes |
| Second | Q128-512a | 110202 | Direct256 | FixedAxes | 128 / 256 | 11.322 | 10.141 | +11.64% | No | Yes | Yes | Yes |
| Second | Q128-513 | 110202 | Direct256 | FixedAxes | 128 / 256 | 54.275 | 44.926 | +20.81% | No | Yes | No | No |
| Second | Q128-511 | 110202 | Direct256 | FixedAxes | 128 / 256 | 54.549 | 46.517 | +17.27% | No | Yes | Yes | Yes |
| Second | Q127-512a | 110202 | Direct256 | FixedAxes | 64 / 256 | 36.707 | 29.918 | +22.69% | No | Yes | Yes | Yes |
| Second | Q128-512b | 110202 | Direct256 | FixedAxes | 128 / 256 | 12.653 | 11.068 | +14.31% | No | Yes | Yes | Yes |
| Second | Q127-511 | 110201 | Direct256 | FixedAxes | 64 / 256 | 42.399 | 36.491 | +16.19% | No | Yes | Yes | Yes |
| Second | Q127-512b | 110201 | Direct256 | FixedAxes | 64 / 256 | 14.404 | 12.621 | +14.12% | No | Yes | Yes | Yes |
| Second | Q128-513 | 110201 | Direct256 | FixedAxes | 128 / 256 | 13.435 | 11.935 | +12.57% | No | Yes | Yes | Yes |
| Second | Q128-511 | 110201 | Direct256 | FixedAxes | 128 / 256 | 12.298 | 10.753 | +14.37% | No | Yes | Yes | Yes |
| Second | Q127-512a | 110201 | Direct256 | FixedAxes | 64 / 256 | 12.153 | 10.499 | +15.75% | No | Yes | Yes | Yes |
| Second | Q127-513 | 110201 | Direct256 | FixedAxes | 64 / 256 | 48.057 | 41.628 | +15.44% | No | Yes | Yes | Yes |

### Completion times for the misses

Each last column counts rounds with CPU last then Metal last, out of ten. Exact ties count toward neither. CPU and Metal finish are median offsets in ms from caller start. Post is the median time from the later completion to return. Each timing cell lists the rule first, then its faster original control. A zero Metal finish means no GPU cases.

| Session | Batch | Fit | Rule | Control | Rule last | Control last | CPU finish | Metal finish | Post |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | Q128-513 | 110203 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.532 / 6.103 | 6.908 / 2.955 | 0.443 / 0.444 |
| First | Q128-512a | 110203 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.910 / 6.545 | 7.563 / 3.105 | 0.489 / 0.459 |
| First | Q127-511 | 110204 | Switch640 | FixedAxes | 10 / 0 | 7 / 3 | 11.591 / 10.067 | 4.948 / 9.860 | 0.565 / 0.556 |
| First | Q128-511 | 110204 | Switch640 | FixedAxes | 10 / 0 | 7 / 3 | 8.842 / 7.625 | 3.124 / 7.751 | 0.503 / 0.491 |
| First | Q127-511 | 110208 | Switch640 | FixedAxes | 10 / 0 | 1 / 9 | 8.861 / 6.932 | 3.226 / 7.579 | 0.539 / 0.499 |
| First | Q127-513 | 110201 | Direct256 | FixedAxes | 10 / 0 | 3 / 7 | 8.713 / 7.032 | 2.662 / 7.166 | 0.495 / 0.471 |
| First | Q128-512a | 110202 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 9.271 / 7.739 | 4.466 / 7.921 | 0.521 / 0.511 |
| First | Q128-511 | 110204 | Direct256 | FixedAxes | 10 / 0 | 7 / 3 | 8.876 / 7.625 | 3.235 / 7.751 | 0.509 / 0.491 |
| First | Q128-512b | 110205 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 9.844 / 7.719 | 3.812 / 8.193 | 0.530 / 0.545 |
| First | Q128-512a | 110207 | Direct256 | FixedAxes | 10 / 0 | 3 / 7 | 8.290 / 7.155 | 3.106 / 7.523 | 0.567 / 0.490 |
| First | Q127-513 | 110208 | Direct256 | FixedAxes | 10 / 0 | 6 / 4 | 10.244 / 7.953 | 3.171 / 7.857 | 0.529 / 0.540 |
| Second | Q128-512a | 110208 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.394 / 6.107 | 7.172 / 2.768 | 0.443 / 0.430 |
| Second | Q127-512b | 110208 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.453 / 6.468 | 7.158 / 2.830 | 0.454 / 0.424 |
| Second | Q128-513 | 110208 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.459 / 6.200 | 7.223 / 3.137 | 0.449 / 0.427 |
| Second | Q127-512a | 110208 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.445 / 6.452 | 7.209 / 2.841 | 0.443 / 0.436 |
| Second | Q128-512b | 110208 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.435 / 6.185 | 7.133 / 2.890 | 0.445 / 0.425 |
| Second | Q128-512a | 110207 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.078 / 5.770 | 6.594 / 2.838 | 0.464 / 0.437 |
| Second | Q128-513 | 110207 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.061 / 5.736 | 6.708 / 2.865 | 0.457 / 0.445 |
| Second | Q127-512a | 110207 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.089 / 6.011 | 6.802 / 2.681 | 0.458 / 0.417 |
| Second | Q128-512b | 110207 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.077 / 5.725 | 6.631 / 2.758 | 0.445 / 0.440 |
| Second | Q127-513 | 110207 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.051 / 6.014 | 6.808 / 2.774 | 0.462 / 0.423 |
| Second | Q127-512b | 110206 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 4.980 / 5.949 | 6.629 / 2.589 | 0.436 / 0.421 |
| Second | Q128-513 | 110206 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 4.992 / 5.660 | 6.709 / 2.961 | 0.449 / 0.432 |
| Second | Q127-512a | 110206 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.011 / 5.893 | 6.782 / 2.789 | 0.414 / 0.402 |
| Second | Q127-513 | 110206 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.051 / 5.990 | 6.651 / 2.793 | 0.505 / 0.485 |
| Second | Q128-512a | 110206 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 4.968 / 5.665 | 6.743 / 2.848 | 0.456 / 0.445 |
| Second | Q127-512a | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.296 / 6.224 | 7.051 / 2.858 | 0.400 / 0.379 |
| Second | Q128-512b | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.249 / 5.948 | 7.037 / 2.897 | 0.452 / 0.418 |
| Second | Q127-513 | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.244 / 6.216 | 7.067 / 2.965 | 0.451 / 0.419 |
| Second | Q128-512a | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.247 / 5.957 | 7.018 / 2.732 | 0.449 / 0.444 |
| Second | Q127-512b | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.291 / 6.196 | 7.176 / 2.818 | 0.448 / 0.418 |
| Second | Q128-513 | 110205 | Switch640 | Flex8 | 0 / 10 | 10 / 0 | 5.264 / 6.019 | 7.221 / 3.374 | 0.520 / 0.490 |
| Second | Q127-513 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 51.487 / 39.953 | 43.729 / 36.232 | 2.369 / 2.417 |
| Second | Q127-511 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 9.789 / 8.372 | 2.929 / 7.315 | 0.522 / 0.531 |
| Second | Q128-511 | 110204 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 13.794 / 11.129 | 4.051 / 7.833 | 0.633 / 0.623 |
| Second | Q127-511 | 110203 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 38.557 / 33.768 | 34.215 / 32.054 | 2.250 / 2.299 |
| Second | Q128-512a | 110203 | Switch640 | FixedAxes | 10 / 0 | 9 / 1 | 15.193 / 12.459 | 13.102 / 9.433 | 0.987 / 0.680 |
| Second | Q128-511 | 110203 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 11.470 / 9.896 | 3.419 / 7.386 | 0.694 / 0.689 |
| Second | Q127-511 | 110202 | Switch640 | FixedAxes | 10 / 0 | 9 / 1 | 15.792 / 14.068 | 6.196 / 10.006 | 0.709 / 0.707 |
| Second | Q128-511 | 110202 | Switch640 | FixedAxes | 10 / 0 | 9 / 1 | 52.356 / 44.232 | 39.055 / 43.103 | 2.902 / 2.480 |
| Second | Q127-511 | 110201 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 39.152 / 34.353 | 34.836 / 32.850 | 2.099 / 2.102 |
| Second | Q128-511 | 110201 | Switch640 | FixedAxes | 10 / 0 | 10 / 0 | 11.428 / 10.148 | 3.327 / 8.206 | 0.618 / 0.615 |
| Second | Q127-513 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 45.350 / 39.953 | 32.701 / 36.232 | 2.284 / 2.417 |
| Second | Q127-511 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 9.821 / 8.372 | 2.849 / 7.315 | 0.509 / 0.531 |
| Second | Q128-512a | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 14.675 / 12.863 | 3.583 / 7.630 | 0.698 / 0.702 |
| Second | Q127-512b | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 43.626 / 35.481 | 32.292 / 33.148 | 2.270 / 2.161 |
| Second | Q128-511 | 110204 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 13.778 / 11.129 | 4.193 / 7.833 | 0.645 / 0.623 |
| Second | Q128-512b | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 11.575 / 9.661 | 3.189 / 7.401 | 0.621 / 0.628 |
| Second | Q127-513 | 110203 | Direct256 | FixedAxes | 10 / 0 | 8 / 2 | 39.955 / 35.742 | 31.560 / 32.885 | 2.211 / 2.026 |
| Second | Q127-511 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 39.179 / 33.768 | 31.320 / 32.054 | 2.294 / 2.299 |
| Second | Q128-512a | 110203 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 18.413 / 12.459 | 8.113 / 9.433 | 0.714 / 0.680 |
| Second | Q127-512b | 110203 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 11.824 / 9.908 | 3.105 / 7.451 | 0.679 / 0.680 |
| Second | Q128-513 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 46.968 / 40.695 | 34.513 / 37.386 | 2.068 / 2.180 |
| Second | Q128-511 | 110203 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 11.187 / 9.896 | 3.245 / 7.386 | 0.680 / 0.689 |
| Second | Q127-512a | 110203 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 13.146 / 11.181 | 3.304 / 7.894 | 0.643 / 0.639 |
| Second | Q127-513 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 37.049 / 30.416 | 32.269 / 29.776 | 2.198 / 2.161 |
| Second | Q127-511 | 110202 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 15.983 / 14.068 | 4.497 / 10.006 | 0.736 / 0.707 |
| Second | Q128-512a | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 10.722 / 9.532 | 3.079 / 6.995 | 0.599 / 0.610 |
| Second | Q128-513 | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 52.015 / 42.582 | 39.711 / 37.148 | 2.339 / 2.528 |
| Second | Q128-511 | 110202 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 51.547 / 44.232 | 38.683 / 43.103 | 2.729 / 2.480 |
| Second | Q127-512a | 110202 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 34.367 / 27.815 | 26.273 / 27.655 | 2.196 / 1.560 |
| Second | Q128-512b | 110202 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 12.003 / 10.435 | 3.357 / 7.014 | 0.644 / 0.634 |
| Second | Q127-511 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 40.309 / 34.353 | 32.789 / 32.850 | 2.042 / 2.102 |
| Second | Q127-512b | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 13.703 / 11.672 | 3.900 / 7.616 | 0.701 / 0.710 |
| Second | Q128-513 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 12.754 / 11.252 | 3.240 / 7.340 | 0.670 / 0.673 |
| Second | Q128-511 | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 11.646 / 10.148 | 3.307 / 8.206 | 0.617 / 0.615 |
| Second | Q127-512a | 110201 | Direct256 | FixedAxes | 10 / 0 | 10 / 0 | 11.552 / 9.849 | 3.152 / 7.361 | 0.622 / 0.648 |
| Second | Q127-513 | 110201 | Direct256 | FixedAxes | 10 / 0 | 9 / 1 | 45.917 / 39.423 | 33.762 / 34.035 | 2.300 / 2.237 |
