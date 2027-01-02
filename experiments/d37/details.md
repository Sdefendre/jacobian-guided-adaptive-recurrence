# D3.7 · Calibration and timing ledger

[Findings](README.md) · [Protocol](protocol.md) · [Explorer](results.html) · [Unrounded results](summary.json)

Short runs two calibration calls. Long runs six independent calls. Each pass receives its own warmup and pays the full price over 528 requests. Each original has a separately timed repeat. Positive savings favor the calibrated policy.

## Decisions by fit

First pair reconstructs the choice from the first two calls inside the long pass. Short is a separate live measurement. Price includes the calls and the decision. Rates are microseconds per request.

| Session | Fit | First | Short | Long | First pair | Short ms | Long ms | Short µs | Long µs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 110204 | short | 128 | 256 | 256 | 31.386 | 98.001 | 59.44 | 185.61 |
| first | 110205 | long | 128 | 128 | 128 | 16.530 | 47.541 | 31.31 | 90.04 |
| first | 110206 | short | 128 | 128 | 128 | 13.951 | 79.578 | 26.42 | 150.72 |
| first | 110207 | long | 256 | 128 | 128 | 17.068 | 50.771 | 32.33 | 96.16 |
| first | 110208 | short | 128 | 128 | 128 | 21.176 | 50.701 | 40.11 | 96.03 |
| first | 110201 | long | 256 | 256 | 128 | 18.499 | 80.289 | 35.04 | 152.06 |
| first | 110202 | short | 256 | 128 | 128 | 31.963 | 43.212 | 60.54 | 81.84 |
| first | 110203 | long | 128 | 128 | 128 | 15.090 | 42.215 | 28.58 | 79.95 |
| second | 110203 | short | 128 | 128 | 128 | 13.989 | 40.766 | 26.49 | 77.21 |
| second | 110202 | long | 128 | 128 | 128 | 14.616 | 41.850 | 27.68 | 79.26 |
| second | 110201 | short | 128 | 128 | 128 | 15.306 | 40.828 | 28.99 | 77.33 |
| second | 110208 | long | 128 | 128 | 128 | 14.835 | 43.279 | 28.10 | 81.97 |
| second | 110207 | short | 128 | 128 | 128 | 14.195 | 40.759 | 26.89 | 77.20 |
| second | 110206 | long | 128 | 128 | 128 | 14.776 | 43.363 | 27.98 | 82.13 |
| second | 110205 | short | 128 | 128 | 128 | 14.214 | 41.850 | 26.92 | 79.26 |
| second | 110204 | long | 128 | 128 | 128 | 14.177 | 43.794 | 26.85 | 82.94 |

## Timing integrity

| Session | Settled | Load > 32 | Median load | Longest s | Max skew s | Gaps | Clean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | True | 0 | 11.76 | 8.194 | 0.00012 | 0 | True |
| second | True | 0 | 6.37 | 3.351 | 0.00003 | 0 | True |

Intervals start before the first pass warmup. The summary records every flagged interval by zero-based block number.

## Natural sweep by order

Short savings over Long, the Short pass’s Direct256 and the ratio of each pass to its own Direct256. The order breakdown is descriptive.

| Session | First | Call | Pairs | vs Long | vs Direct | Normalized |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| first | all | original | 96 | -0.783% | -0.332% | -0.284% |
| first | all | repeat | 96 | -0.475% | -1.932% | -0.395% |
| first | short | original | 48 | -0.209% | +0.560% | +0.424% |
| first | short | repeat | 48 | +0.037% | -1.177% | +0.204% |
| first | long | original | 48 | -1.409% | -1.313% | -1.061% |
| first | long | repeat | 48 | -1.035% | -2.761% | -1.051% |
| second | all | original | 96 | -0.176% | +0.719% | +0.896% |
| second | all | repeat | 96 | -0.285% | +0.101% | +0.487% |
| second | short | original | 48 | +0.458% | +0.724% | +1.080% |
| second | short | repeat | 48 | +0.432% | +0.398% | +0.846% |
| second | long | original | 48 | -0.796% | +0.713% | +0.717% |
| second | long | repeat | 48 | -0.985% | -0.187% | +0.138% |

## All cohort comparisons

Changed counts allocation differences from Direct256 in the same pass. Controlled scores only L = 640. Crossover scores the disputed subset of extra. Unchanged subsets include any matching allocations inside the disputed range. Inside counts pairs within 10% of the faster matched control. Wins compare batch means. Times are milliseconds.

| Session | Pass | Group | Call | Pairs | Changed | Raw | Charged | Inside | vs Direct | Wins | vs Switch | Wins |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | short | main | original | 96 | 3 | 9.7519 | 9.7911 | 90 | -0.332% | 6/12 | -0.458% | 5/12 |
| first | short | main | repeat | 96 | 3 | 9.8695 | 9.9087 | 86 | -1.932% | 3/12 | -1.192% | 2/12 |
| first | short | extra | original | 128 | 14 | 8.0038 | 8.0430 | 118 | -0.092% | 9/16 | +0.599% | 11/16 |
| first | short | extra | repeat | 128 | 14 | 7.9396 | 7.9788 | 121 | +0.784% | 10/16 | +0.555% | 11/16 |
| first | short | transfer | original | 64 | 0 | 11.7538 | 11.7930 | 63 | -0.046% | 4/8 | +0.502% | 4/8 |
| first | short | transfer | repeat | 64 | 0 | 11.6776 | 11.7168 | 63 | +0.805% | 6/8 | +0.612% | 4/8 |
| first | short | boundary | original | 64 | 33 | 8.3824 | 8.4216 | 52 | +1.452% | 6/8 | +0.507% | 4/8 |
| first | short | boundary | repeat | 64 | 33 | 8.3913 | 8.4305 | 51 | +1.241% | 5/8 | -1.502% | 2/8 |
| first | short | controlled | original | 32 | 22 | 8.2786 | 8.3178 | 28 | +2.701% | 4/4 | +1.112% | 3/4 |
| first | short | controlled | repeat | 32 | 22 | 8.3942 | 8.4334 | 26 | +1.672% | 3/4 | -1.825% | 1/4 |
| first | short | crossover | original | 24 | 14 | 7.9801 | 8.0193 | 21 | -0.796% | 1/3 | +0.369% | 1/3 |
| first | short | crossover | repeat | 24 | 14 | 7.8934 | 7.9326 | 23 | +1.653% | 2/3 | -0.059% | 2/3 |
| first | short | main_unchanged | original | 93 | 0 | 9.7974 | 9.8365 | 87 | -0.513% | 5/12 | -0.493% | 5/12 |
| first | short | main_unchanged | repeat | 93 | 0 | 9.9145 | 9.9536 | 83 | -2.055% | 3/12 | -1.226% | 2/12 |
| first | short | extra_unchanged | original | 114 | 0 | 7.9786 | 8.0176 | 107 | -0.144% | 8/15 | +0.901% | 11/15 |
| first | short | extra_unchanged | repeat | 114 | 0 | 7.9266 | 7.9657 | 108 | +0.441% | 9/15 | +0.695% | 10/15 |
| first | short | transfer_unchanged | original | 64 | 0 | 11.7538 | 11.7930 | 63 | -0.046% | 4/8 | +0.502% | 4/8 |
| first | short | transfer_unchanged | repeat | 64 | 0 | 11.6776 | 11.7168 | 63 | +0.805% | 6/8 | +0.612% | 4/8 |
| first | short | boundary_unchanged | original | 31 | 0 | 8.3711 | 8.4093 | 24 | -0.069% | 2/5 | +1.048% | 3/5 |
| first | short | boundary_unchanged | repeat | 31 | 0 | 8.3982 | 8.4364 | 24 | -0.801% | 2/5 | -1.797% | 1/5 |
| first | long | main | original | 96 | 2 | 9.5985 | 9.7151 | 93 | -0.048% | 6/12 | -0.608% | 4/12 |
| first | long | main | repeat | 96 | 2 | 9.7453 | 9.8618 | 90 | -1.531% | 3/12 | -2.158% | 2/12 |
| first | long | extra | original | 128 | 12 | 7.7636 | 7.8801 | 118 | -0.896% | 4/16 | -0.805% | 6/16 |
| first | long | extra | repeat | 128 | 12 | 7.8668 | 7.9834 | 118 | -2.090% | 2/16 | -2.995% | 4/16 |
| first | long | transfer | original | 64 | 0 | 12.1958 | 12.3124 | 63 | -0.503% | 1/8 | -0.407% | 3/8 |
| first | long | transfer | repeat | 64 | 0 | 12.2733 | 12.3899 | 62 | -1.262% | 1/8 | -0.845% | 3/8 |
| first | long | boundary | original | 64 | 30 | 7.8712 | 7.9878 | 58 | -0.484% | 3/8 | +0.286% | 4/8 |
| first | long | boundary | repeat | 64 | 30 | 7.9653 | 8.0819 | 55 | -0.734% | 2/8 | -0.094% | 5/8 |
| first | long | controlled | original | 32 | 20 | 8.1395 | 8.2561 | 30 | -1.438% | 1/4 | +0.065% | 2/4 |
| first | long | controlled | repeat | 32 | 20 | 8.1749 | 8.2914 | 27 | +0.738% | 2/4 | +1.003% | 3/4 |
| first | long | crossover | original | 24 | 12 | 8.2905 | 8.4071 | 22 | +2.268% | 2/3 | +1.195% | 2/3 |
| first | long | crossover | repeat | 24 | 12 | 8.2785 | 8.3951 | 19 | +2.683% | 2/3 | -1.180% | 1/3 |
| first | long | main_unchanged | original | 94 | 0 | 9.5837 | 9.6992 | 92 | -0.278% | 6/12 | -0.648% | 4/12 |
| first | long | main_unchanged | repeat | 94 | 0 | 9.7386 | 9.8541 | 88 | -1.691% | 2/12 | -2.252% | 2/12 |
| first | long | extra_unchanged | original | 116 | 0 | 7.6371 | 7.7519 | 108 | -1.595% | 2/15 | -1.056% | 5/15 |
| first | long | extra_unchanged | repeat | 116 | 0 | 7.7494 | 7.8641 | 109 | -2.991% | 1/15 | -2.950% | 4/15 |
| first | long | transfer_unchanged | original | 64 | 0 | 12.1958 | 12.3124 | 63 | -0.503% | 1/8 | -0.407% | 3/8 |
| first | long | transfer_unchanged | repeat | 64 | 0 | 12.2733 | 12.3899 | 62 | -1.262% | 1/8 | -0.845% | 3/8 |
| first | long | boundary_unchanged | original | 34 | 0 | 7.7028 | 7.8101 | 28 | -1.908% | 0/5 | +0.501% | 3/5 |
| first | long | boundary_unchanged | repeat | 34 | 0 | 7.7964 | 7.9037 | 28 | -2.758% | 0/5 | -1.421% | 2/5 |
| second | short | main | original | 96 | 0 | 7.9302 | 7.9577 | 94 | +0.719% | 8/12 | +0.870% | 8/12 |
| second | short | main | repeat | 96 | 0 | 7.9308 | 7.9583 | 94 | +0.101% | 8/12 | +0.918% | 7/12 |
| second | short | extra | original | 128 | 0 | 6.6490 | 6.6764 | 127 | +0.187% | 7/16 | +0.884% | 8/16 |
| second | short | extra | repeat | 128 | 0 | 6.6744 | 6.7018 | 125 | -0.273% | 7/16 | +0.209% | 6/16 |
| second | short | transfer | original | 64 | 0 | 10.1366 | 10.1641 | 58 | -0.645% | 1/8 | -1.193% | 1/8 |
| second | short | transfer | repeat | 64 | 0 | 10.1329 | 10.1604 | 58 | -0.639% | 2/8 | -0.474% | 3/8 |
| second | short | boundary | original | 64 | 24 | 6.7548 | 6.7823 | 63 | +1.698% | 7/8 | +7.681% | 7/8 |
| second | short | boundary | repeat | 64 | 24 | 6.7997 | 6.8272 | 62 | +1.625% | 6/8 | +6.830% | 6/8 |
| second | short | controlled | original | 32 | 16 | 6.6735 | 6.7010 | 32 | +2.262% | 4/4 | +10.608% | 4/4 |
| second | short | controlled | repeat | 32 | 16 | 6.6882 | 6.7156 | 31 | +2.714% | 3/4 | +9.933% | 4/4 |
| second | short | crossover | original | 24 | 0 | 7.2161 | 7.2436 | 24 | -0.135% | 1/3 | +4.360% | 2/3 |
| second | short | crossover | repeat | 24 | 0 | 7.2463 | 7.2738 | 22 | -0.062% | 1/3 | +4.351% | 3/3 |
| second | short | main_unchanged | original | 96 | 0 | 7.9302 | 7.9577 | 94 | +0.719% | 8/12 | +0.870% | 8/12 |
| second | short | main_unchanged | repeat | 96 | 0 | 7.9308 | 7.9583 | 94 | +0.101% | 8/12 | +0.918% | 7/12 |
| second | short | extra_unchanged | original | 128 | 0 | 6.6490 | 6.6764 | 127 | +0.187% | 7/16 | +0.884% | 8/16 |
| second | short | extra_unchanged | repeat | 128 | 0 | 6.6744 | 6.7018 | 125 | -0.273% | 7/16 | +0.209% | 6/16 |
| second | short | transfer_unchanged | original | 64 | 0 | 10.1366 | 10.1641 | 58 | -0.645% | 1/8 | -1.193% | 1/8 |
| second | short | transfer_unchanged | repeat | 64 | 0 | 10.1329 | 10.1604 | 58 | -0.639% | 2/8 | -0.474% | 3/8 |
| second | short | boundary_unchanged | original | 40 | 0 | 6.7369 | 6.7644 | 40 | +0.691% | 4/5 | +6.588% | 4/5 |
| second | short | boundary_unchanged | repeat | 40 | 0 | 6.7706 | 6.7981 | 39 | +0.308% | 3/5 | +6.157% | 3/5 |
| second | long | main | original | 96 | 0 | 7.8640 | 7.9437 | 96 | -0.179% | 4/12 | -0.283% | 2/12 |
| second | long | main | repeat | 96 | 0 | 7.8561 | 7.9357 | 96 | -0.388% | 4/12 | -0.093% | 3/12 |
| second | long | extra | original | 128 | 0 | 6.5673 | 6.6470 | 128 | -0.770% | 3/16 | -0.179% | 5/16 |
| second | long | extra | repeat | 128 | 0 | 6.5943 | 6.6739 | 127 | -0.746% | 4/16 | -0.635% | 2/16 |
| second | long | transfer | original | 64 | 0 | 10.0497 | 10.1293 | 60 | -0.174% | 3/8 | -1.273% | 0/8 |
| second | long | transfer | repeat | 64 | 0 | 10.0721 | 10.1517 | 57 | -0.522% | 3/8 | -0.984% | 2/8 |
| second | long | boundary | original | 64 | 24 | 6.6869 | 6.7666 | 64 | +0.747% | 4/8 | +6.506% | 6/8 |
| second | long | boundary | repeat | 64 | 24 | 6.6859 | 6.7656 | 64 | +0.741% | 4/8 | +6.732% | 6/8 |
| second | long | controlled | original | 32 | 16 | 6.6890 | 6.7687 | 32 | +1.563% | 3/4 | +8.531% | 4/4 |
| second | long | controlled | repeat | 32 | 16 | 6.6911 | 6.7708 | 32 | +1.595% | 3/4 | +8.652% | 4/4 |
| second | long | crossover | original | 24 | 0 | 7.1259 | 7.2055 | 24 | -1.319% | 0/3 | +3.310% | 3/3 |
| second | long | crossover | repeat | 24 | 0 | 7.1293 | 7.2089 | 24 | -0.649% | 1/3 | +4.275% | 2/3 |
| second | long | main_unchanged | original | 96 | 0 | 7.8640 | 7.9437 | 96 | -0.179% | 4/12 | -0.283% | 2/12 |
| second | long | main_unchanged | repeat | 96 | 0 | 7.8561 | 7.9357 | 96 | -0.388% | 4/12 | -0.093% | 3/12 |
| second | long | extra_unchanged | original | 128 | 0 | 6.5673 | 6.6470 | 128 | -0.770% | 3/16 | -0.179% | 5/16 |
| second | long | extra_unchanged | repeat | 128 | 0 | 6.5943 | 6.6739 | 127 | -0.746% | 4/16 | -0.635% | 2/16 |
| second | long | transfer_unchanged | original | 64 | 0 | 10.0497 | 10.1293 | 60 | -0.174% | 3/8 | -1.273% | 0/8 |
| second | long | transfer_unchanged | repeat | 64 | 0 | 10.0721 | 10.1517 | 57 | -0.522% | 3/8 | -0.984% | 2/8 |
| second | long | boundary_unchanged | original | 40 | 0 | 6.6718 | 6.7515 | 40 | -0.755% | 1/5 | +5.382% | 3/5 |
| second | long | boundary_unchanged | repeat | 40 | 0 | 6.6676 | 6.7473 | 40 | -0.483% | 1/5 | +5.608% | 3/5 |

## Main batches

Q and L count wall scores at most five and 15. Each entry averages eight fit medians. The last two columns count adaptive pairs inside the ceiling on original and repeat.

| Session | Batch | Pass | Q | L | Changed | Flex8 | FixedAxes | Direct | Switch | Paid | Repeat | Inside | Rep |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | S128 | short | 128 | 256 | 0 | 6.063 | 8.352 | 6.333 | 6.157 | 6.125 | 6.254 | 7 | 8 |
| first | S128 | long | 128 | 256 | 0 | 5.327 | 7.965 | 5.241 | 5.353 | 5.390 | 5.404 | 8 | 7 |
| first | S512 | short | 128 | 640 | 3 | 8.943 | 8.641 | 8.850 | 8.668 | 8.846 | 8.936 | 7 | 6 |
| first | S512 | long | 128 | 640 | 2 | 8.307 | 8.212 | 8.577 | 8.428 | 8.248 | 8.148 | 6 | 8 |
| first | S704 | short | 128 | 832 | 0 | 8.383 | 7.823 | 7.852 | 7.928 | 7.984 | 8.136 | 8 | 7 |
| first | S704 | long | 128 | 832 | 0 | 9.352 | 8.824 | 8.716 | 8.924 | 8.947 | 8.897 | 8 | 8 |
| first | S768 | short | 128 | 896 | 0 | 10.858 | 9.665 | 9.834 | 9.907 | 9.601 | 9.799 | 8 | 7 |
| first | S768 | long | 128 | 896 | 0 | 10.587 | 10.253 | 10.368 | 10.045 | 10.309 | 10.026 | 8 | 8 |
| first | S831 | short | 127 | 959 | 0 | 9.820 | 8.939 | 8.721 | 8.741 | 8.833 | 8.952 | 7 | 7 |
| first | S831 | long | 127 | 959 | 0 | 10.137 | 9.369 | 8.954 | 9.180 | 9.256 | 9.137 | 8 | 8 |
| first | S832 | short | 128 | 960 | 0 | 10.653 | 9.734 | 9.675 | 9.799 | 9.725 | 9.843 | 8 | 8 |
| first | S832 | long | 128 | 960 | 0 | 9.564 | 8.641 | 8.716 | 8.518 | 8.715 | 8.727 | 8 | 8 |
| first | S864 | short | 128 | 992 | 0 | 11.596 | 10.412 | 10.820 | 10.708 | 10.733 | 10.583 | 8 | 8 |
| first | S864 | long | 128 | 992 | 0 | 10.015 | 9.442 | 9.238 | 9.226 | 9.175 | 9.368 | 8 | 8 |
| first | S895 | short | 128 | 1023 | 0 | 9.664 | 8.931 | 8.961 | 9.139 | 9.191 | 9.069 | 8 | 8 |
| first | S895 | long | 128 | 1023 | 0 | 9.653 | 8.808 | 8.873 | 9.022 | 8.981 | 8.945 | 8 | 8 |
| first | S896 | short | 128 | 1024 | 0 | 11.053 | 10.312 | 10.407 | 10.462 | 10.135 | 10.618 | 7 | 7 |
| first | S896 | long | 128 | 1024 | 0 | 11.642 | 10.671 | 10.497 | 10.559 | 10.497 | 10.873 | 8 | 7 |
| first | S897 | short | 128 | 1025 | 0 | 10.280 | 9.527 | 9.342 | 9.271 | 9.525 | 9.540 | 8 | 8 |
| first | S897 | long | 128 | 1025 | 0 | 10.012 | 9.072 | 9.265 | 9.088 | 9.170 | 9.481 | 8 | 7 |
| first | S960 | short | 128 | 1088 | 0 | 10.771 | 9.733 | 9.918 | 10.020 | 9.836 | 10.175 | 7 | 6 |
| first | S960 | long | 128 | 1088 | 0 | 10.956 | 10.135 | 10.363 | 9.995 | 10.106 | 10.780 | 8 | 7 |
| first | S1792 | short | 128 | 1920 | 0 | 17.228 | 16.644 | 16.391 | 16.158 | 16.959 | 17.000 | 7 | 6 |
| first | S1792 | long | 128 | 1920 | 0 | 17.611 | 19.288 | 17.716 | 17.537 | 17.788 | 18.556 | 7 | 6 |
| second | S128 | short | 128 | 256 | 0 | 4.889 | 7.682 | 4.746 | 4.900 | 4.859 | 4.800 | 8 | 8 |
| second | S128 | long | 128 | 256 | 0 | 4.728 | 7.590 | 4.742 | 4.675 | 4.823 | 4.824 | 8 | 8 |
| second | S512 | short | 128 | 640 | 0 | 6.494 | 7.290 | 6.567 | 7.318 | 6.503 | 6.489 | 8 | 8 |
| second | S512 | long | 128 | 640 | 0 | 6.691 | 7.365 | 6.642 | 7.365 | 6.694 | 6.631 | 8 | 8 |
| second | S704 | short | 128 | 832 | 0 | 8.008 | 7.668 | 7.636 | 7.655 | 7.641 | 7.822 | 8 | 7 |
| second | S704 | long | 128 | 832 | 0 | 7.838 | 7.679 | 7.740 | 7.531 | 7.645 | 7.617 | 8 | 8 |
| second | S768 | short | 128 | 896 | 0 | 7.958 | 7.565 | 7.699 | 7.699 | 7.641 | 7.558 | 8 | 8 |
| second | S768 | long | 128 | 896 | 0 | 7.954 | 7.639 | 7.698 | 7.562 | 7.782 | 7.799 | 8 | 8 |
| second | S831 | short | 128 | 959 | 0 | 9.014 | 8.163 | 8.659 | 8.195 | 8.462 | 8.172 | 6 | 8 |
| second | S831 | long | 128 | 959 | 0 | 8.393 | 7.701 | 7.684 | 7.693 | 7.696 | 7.727 | 8 | 8 |
| second | S832 | short | 127 | 960 | 0 | 8.515 | 7.704 | 7.809 | 7.800 | 7.724 | 7.729 | 8 | 8 |
| second | S832 | long | 127 | 960 | 0 | 9.019 | 7.921 | 8.024 | 8.120 | 8.138 | 8.068 | 8 | 8 |
| second | S864 | short | 128 | 992 | 0 | 8.887 | 8.018 | 8.255 | 8.113 | 8.110 | 8.228 | 8 | 7 |
| second | S864 | long | 128 | 992 | 0 | 8.354 | 7.656 | 7.755 | 7.713 | 7.772 | 7.777 | 8 | 8 |
| second | S895 | short | 128 | 1023 | 0 | 8.851 | 8.092 | 8.159 | 8.187 | 8.210 | 8.116 | 8 | 8 |
| second | S895 | long | 128 | 1023 | 0 | 8.813 | 8.129 | 8.231 | 8.054 | 8.197 | 8.124 | 8 | 8 |
| second | S896 | short | 128 | 1024 | 0 | 8.764 | 7.895 | 8.005 | 7.953 | 7.873 | 8.015 | 8 | 8 |
| second | S896 | long | 128 | 1024 | 0 | 8.764 | 7.739 | 7.796 | 7.780 | 7.838 | 7.822 | 8 | 8 |
| second | S897 | short | 127 | 1025 | 0 | 8.774 | 7.836 | 7.919 | 7.764 | 7.796 | 7.794 | 8 | 8 |
| second | S897 | long | 127 | 1025 | 0 | 8.987 | 7.839 | 7.930 | 7.903 | 7.864 | 7.960 | 8 | 8 |
| second | S960 | short | 128 | 1088 | 0 | 9.262 | 8.036 | 8.015 | 7.997 | 7.920 | 8.051 | 8 | 8 |
| second | S960 | long | 128 | 1088 | 0 | 9.114 | 8.173 | 8.257 | 8.110 | 8.194 | 8.212 | 8 | 8 |
| second | S1792 | short | 128 | 1920 | 0 | 13.258 | 12.669 | 12.714 | 12.749 | 12.755 | 12.728 | 8 | 8 |
| second | S1792 | long | 128 | 1920 | 0 | 12.853 | 12.504 | 12.655 | 12.551 | 12.680 | 12.668 | 8 | 8 |

### Main misses

Same means the ordered CPU and GPU assignments match the faster control for that measurement. All times are milliseconds.

| Session | Batch | Pass | Fit | Policy | GPU | Best | Best ms | Time | Excess | Same |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | S128 | short | 110204 | direct256 | 128 | flex8 | 6.472 | 7.341 | +13.425% | yes |
| first | S128 | short | 110203 | calibrated | 128 | flex8 | 5.354 | 5.955 | +11.237% | yes |
| first | S128 | short | 110203 | direct256 | 128 | flex8 | 5.354 | 6.061 | +13.208% | yes |
| first | S128 | long | 110201 | switch640 | 128 | flex8 | 7.010 | 7.861 | +12.136% | yes |
| first | S128 | long | 110201 | calrepeat | 128 | flexrepeat | 6.300 | 7.600 | +20.630% | yes |
| first | S128 | long | 110201 | directrepeat | 128 | flexrepeat | 6.300 | 6.946 | +10.256% | yes |
| first | S512 | short | 110204 | directrepeat | 128 | flexrepeat | 7.870 | 8.810 | +11.939% | yes |
| first | S512 | short | 110204 | switchrepeat | 256 | flexrepeat | 7.870 | 9.110 | +15.754% | no |
| first | S512 | short | 110205 | switch640 | 256 | flex8 | 6.740 | 7.657 | +13.620% | no |
| first | S512 | short | 110205 | switchrepeat | 256 | flexrepeat | 6.530 | 7.439 | +13.924% | no |
| first | S512 | short | 110206 | calrepeat | 128 | flexrepeat | 8.087 | 9.414 | +16.401% | yes |
| first | S512 | short | 110208 | calibrated | 128 | fixedaxes | 11.718 | 13.949 | +19.031% | no |
| first | S512 | short | 110208 | calrepeat | 128 | flexrepeat | 12.774 | 14.081 | +10.229% | yes |
| first | S512 | short | 110202 | direct256 | 128 | fixedaxes | 8.291 | 9.304 | +12.212% | no |
| first | S512 | short | 110202 | switch640 | 256 | fixedaxes | 8.291 | 9.156 | +10.431% | yes |
| first | S512 | short | 110202 | directrepeat | 128 | fixedrepeat | 8.487 | 9.479 | +11.688% | no |
| first | S512 | long | 110204 | calibrated | 256 | fixedaxes | 11.177 | 12.611 | +12.832% | yes |
| first | S512 | long | 110204 | direct256 | 128 | fixedaxes | 11.177 | 13.762 | +23.124% | no |
| first | S512 | long | 110204 | switch640 | 256 | fixedaxes | 11.177 | 13.029 | +16.567% | yes |
| first | S512 | long | 110206 | switch640 | 256 | flex8 | 6.970 | 7.675 | +10.106% | no |
| first | S512 | long | 110206 | switchrepeat | 256 | flexrepeat | 6.941 | 8.037 | +15.795% | no |
| first | S512 | long | 110207 | switchrepeat | 256 | flexrepeat | 6.298 | 7.163 | +13.734% | no |
| first | S512 | long | 110208 | calibrated | 128 | fixedaxes | 8.422 | 9.354 | +11.067% | no |
| first | S512 | long | 110208 | direct256 | 128 | fixedaxes | 8.422 | 9.873 | +17.225% | no |
| first | S704 | short | 110201 | calrepeat | 256 | fixedrepeat | 7.827 | 9.094 | +16.185% | yes |
| first | S704 | long | 110207 | switch640 | 256 | fixedaxes | 10.800 | 12.591 | +16.584% | yes |
| first | S768 | short | 110206 | calrepeat | 256 | fixedrepeat | 8.060 | 8.875 | +10.112% | yes |
| first | S768 | short | 110201 | switch640 | 256 | fixedaxes | 8.802 | 9.884 | +12.293% | yes |
| first | S768 | long | 110208 | switch640 | 256 | fixedaxes | 9.165 | 10.265 | +11.998% | yes |
| first | S831 | short | 110206 | calibrated | 256 | fixedaxes | 8.200 | 9.152 | +11.602% | yes |
| first | S831 | short | 110201 | calrepeat | 256 | fixedrepeat | 9.047 | 11.663 | +28.914% | yes |
| first | S831 | short | 110201 | directrepeat | 256 | fixedrepeat | 9.047 | 10.007 | +10.605% | yes |
| first | S832 | short | 110206 | direct256 | 256 | fixedaxes | 10.147 | 11.429 | +12.633% | yes |
| first | S832 | short | 110206 | switch640 | 256 | fixedaxes | 10.147 | 11.255 | +10.915% | yes |
| first | S832 | long | 110201 | directrepeat | 256 | fixedrepeat | 9.341 | 10.808 | +15.703% | yes |
| first | S864 | short | 110207 | direct256 | 256 | fixedaxes | 11.810 | 13.790 | +16.762% | yes |
| first | S864 | short | 110208 | direct256 | 256 | fixedaxes | 11.852 | 13.309 | +12.297% | yes |
| first | S864 | short | 110208 | switch640 | 256 | fixedaxes | 11.852 | 13.128 | +10.770% | yes |
| first | S864 | long | 110201 | direct256 | 256 | flex8 | 11.823 | 13.455 | +13.800% | no |
| first | S895 | short | 110207 | switch640 | 256 | fixedaxes | 7.279 | 8.144 | +11.881% | yes |
| first | S895 | short | 110201 | switchrepeat | 256 | fixedrepeat | 10.574 | 11.707 | +10.710% | yes |
| first | S896 | short | 110208 | direct256 | 256 | fixedaxes | 15.898 | 17.572 | +10.530% | yes |
| first | S896 | short | 110208 | calrepeat | 256 | fixedrepeat | 15.959 | 17.860 | +11.918% | yes |
| first | S896 | short | 110202 | calibrated | 256 | fixedaxes | 10.501 | 11.732 | +11.725% | yes |
| first | S896 | short | 110202 | switch640 | 256 | fixedaxes | 10.501 | 12.372 | +17.816% | yes |
| first | S896 | long | 110204 | calrepeat | 256 | fixedrepeat | 17.936 | 21.687 | +20.918% | yes |
| first | S896 | long | 110208 | switch640 | 256 | fixedaxes | 9.214 | 10.361 | +12.452% | yes |
| first | S897 | long | 110206 | calrepeat | 256 | fixedrepeat | 9.733 | 10.903 | +12.025% | yes |
| first | S897 | long | 110208 | direct256 | 256 | fixedaxes | 9.894 | 10.887 | +10.038% | yes |
| first | S960 | short | 110201 | calrepeat | 256 | fixedrepeat | 10.379 | 13.065 | +25.886% | yes |
| first | S960 | short | 110201 | switchrepeat | 256 | fixedrepeat | 10.379 | 11.852 | +14.198% | yes |
| first | S960 | short | 110203 | calibrated | 256 | fixedaxes | 9.675 | 11.112 | +14.851% | yes |
| first | S960 | short | 110203 | switch640 | 256 | fixedaxes | 9.675 | 10.768 | +11.305% | yes |
| first | S960 | short | 110203 | calrepeat | 256 | fixedrepeat | 9.813 | 11.170 | +13.832% | yes |
| first | S960 | short | 110203 | switchrepeat | 256 | fixedrepeat | 9.813 | 10.938 | +11.467% | yes |
| first | S960 | long | 110207 | calrepeat | 256 | fixedrepeat | 15.080 | 21.378 | +41.759% | yes |
| first | S960 | long | 110207 | directrepeat | 256 | fixedrepeat | 15.080 | 17.696 | +17.346% | yes |
| first | S1792 | short | 110205 | calibrated | 256 | fixedaxes | 15.210 | 17.032 | +11.985% | yes |
| first | S1792 | short | 110205 | calrepeat | 256 | fixedrepeat | 14.410 | 17.046 | +18.294% | yes |
| first | S1792 | short | 110205 | switchrepeat | 256 | fixedrepeat | 14.410 | 18.446 | +28.008% | yes |
| first | S1792 | short | 110207 | calrepeat | 256 | flexrepeat | 17.584 | 19.845 | +12.861% | no |
| first | S1792 | long | 110204 | direct256 | 256 | flex8 | 34.733 | 39.577 | +13.948% | no |
| first | S1792 | long | 110204 | switch640 | 256 | flex8 | 34.733 | 39.214 | +12.903% | no |
| first | S1792 | long | 110204 | calrepeat | 256 | flexrepeat | 39.336 | 45.734 | +16.265% | no |
| first | S1792 | long | 110204 | directrepeat | 256 | flexrepeat | 39.336 | 47.291 | +20.222% | no |
| first | S1792 | long | 110202 | calibrated | 256 | fixedaxes | 14.390 | 16.352 | +13.638% | yes |
| first | S1792 | long | 110202 | calrepeat | 256 | fixedrepeat | 14.032 | 17.139 | +22.139% | yes |
| first | S1792 | long | 110202 | switchrepeat | 256 | fixedrepeat | 14.032 | 17.880 | +27.423% | yes |
| second | S512 | short | 110203 | switch640 | 256 | flex8 | 6.262 | 7.239 | +15.606% | no |
| second | S512 | short | 110203 | switchrepeat | 256 | flexrepeat | 6.318 | 7.162 | +13.365% | no |
| second | S512 | short | 110202 | switch640 | 256 | flex8 | 6.471 | 7.195 | +11.177% | no |
| second | S512 | short | 110202 | switchrepeat | 256 | flexrepeat | 6.419 | 7.229 | +12.620% | no |
| second | S512 | short | 110201 | switch640 | 256 | flex8 | 6.488 | 7.396 | +14.004% | no |
| second | S512 | short | 110201 | switchrepeat | 256 | flexrepeat | 6.450 | 7.280 | +12.876% | no |
| second | S512 | short | 110208 | switchrepeat | 256 | flexrepeat | 6.597 | 7.512 | +13.858% | no |
| second | S512 | short | 110207 | switchrepeat | 256 | flexrepeat | 6.379 | 7.187 | +12.677% | no |
| second | S512 | short | 110206 | switch640 | 256 | flex8 | 6.118 | 7.178 | +17.322% | no |
| second | S512 | short | 110206 | switchrepeat | 256 | flexrepeat | 6.094 | 7.222 | +18.508% | no |
| second | S512 | short | 110205 | switch640 | 256 | flex8 | 6.424 | 7.562 | +17.711% | no |
| second | S512 | short | 110205 | switchrepeat | 256 | flexrepeat | 6.376 | 7.388 | +15.874% | no |
| second | S512 | long | 110203 | switch640 | 256 | flex8 | 6.387 | 7.242 | +13.395% | no |
| second | S512 | long | 110203 | switchrepeat | 256 | flexrepeat | 6.295 | 7.159 | +13.721% | no |
| second | S512 | long | 110202 | switch640 | 256 | flex8 | 6.224 | 7.126 | +14.495% | no |
| second | S512 | long | 110202 | switchrepeat | 256 | flexrepeat | 6.219 | 7.038 | +13.169% | no |
| second | S512 | long | 110201 | switch640 | 256 | flex8 | 6.432 | 7.366 | +14.528% | no |
| second | S512 | long | 110201 | switchrepeat | 256 | flexrepeat | 6.417 | 7.279 | +13.423% | no |
| second | S512 | long | 110208 | switchrepeat | 256 | flexrepeat | 6.902 | 7.647 | +10.791% | no |
| second | S512 | long | 110207 | switchrepeat | 256 | flexrepeat | 6.466 | 7.176 | +10.987% | no |
| second | S704 | short | 110206 | calrepeat | 256 | flexrepeat | 7.167 | 8.099 | +13.012% | no |
| second | S831 | short | 110206 | calibrated | 256 | fixedaxes | 9.277 | 10.269 | +10.700% | yes |
| second | S831 | short | 110206 | direct256 | 256 | fixedaxes | 9.277 | 12.060 | +30.001% | yes |
| second | S831 | short | 110206 | directrepeat | 256 | fixedrepeat | 9.244 | 10.228 | +10.647% | yes |
| second | S831 | short | 110206 | switchrepeat | 256 | fixedrepeat | 9.244 | 11.036 | +19.389% | yes |
| second | S831 | short | 110205 | calibrated | 256 | fixedaxes | 9.212 | 10.241 | +11.179% | yes |
| second | S831 | short | 110205 | direct256 | 256 | fixedaxes | 9.212 | 10.182 | +10.539% | yes |
| second | S831 | short | 110205 | directrepeat | 256 | fixedrepeat | 8.730 | 10.121 | +15.936% | yes |
| second | S831 | long | 110206 | switch640 | 256 | fixedaxes | 7.321 | 8.071 | +10.252% | yes |
| second | S832 | long | 110207 | switch640 | 256 | fixedaxes | 8.375 | 9.353 | +11.670% | yes |
| second | S864 | short | 110205 | calrepeat | 256 | fixedrepeat | 9.126 | 10.873 | +19.142% | yes |
| second | S864 | short | 110205 | switchrepeat | 256 | fixedrepeat | 9.126 | 10.268 | +12.516% | yes |
| second | S864 | long | 110204 | switchrepeat | 256 | fixedrepeat | 7.891 | 8.785 | +11.337% | yes |

## Extra batches

Q and L count wall scores at most five and 15. Each entry averages eight fit medians. The last two columns count adaptive pairs inside the ceiling on original and repeat.

| Session | Batch | Pass | Q | L | Changed | Flex8 | FixedAxes | Direct | Switch | Paid | Repeat | Inside | Rep |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | S160-1 | short | 127 | 288 | 0 | 6.137 | 9.716 | 5.995 | 6.068 | 5.966 | 6.018 | 8 | 8 |
| first | S160-1 | long | 127 | 288 | 0 | 5.834 | 9.593 | 5.823 | 5.947 | 5.898 | 5.953 | 8 | 8 |
| first | S192-2 | short | 128 | 320 | 0 | 6.942 | 8.520 | 6.693 | 7.088 | 6.726 | 6.741 | 7 | 7 |
| first | S192-2 | long | 128 | 320 | 0 | 6.043 | 7.954 | 6.041 | 6.121 | 5.934 | 5.951 | 8 | 8 |
| first | S256-3 | short | 128 | 384 | 0 | 6.825 | 8.296 | 6.710 | 7.218 | 7.049 | 6.818 | 7 | 7 |
| first | S256-3 | long | 128 | 384 | 0 | 6.527 | 7.950 | 6.513 | 6.420 | 6.609 | 6.619 | 7 | 8 |
| first | S320-4 | short | 128 | 448 | 0 | 7.308 | 8.215 | 6.975 | 6.788 | 6.888 | 6.930 | 8 | 8 |
| first | S320-4 | long | 128 | 448 | 0 | 7.220 | 8.444 | 7.499 | 7.260 | 7.766 | 8.116 | 7 | 7 |
| first | S383-5 | short | 128 | 511 | 0 | 7.710 | 8.132 | 7.645 | 7.569 | 7.544 | 7.427 | 8 | 8 |
| first | S383-5 | long | 128 | 511 | 0 | 8.697 | 8.743 | 8.353 | 8.119 | 8.431 | 8.881 | 7 | 6 |
| first | S384-6 | short | 128 | 512 | 0 | 6.649 | 7.523 | 6.574 | 6.648 | 6.808 | 6.658 | 7 | 7 |
| first | S384-6 | long | 128 | 512 | 0 | 7.157 | 7.702 | 6.846 | 7.051 | 7.178 | 7.278 | 6 | 8 |
| first | S416-7 | short | 127 | 544 | 0 | 9.108 | 8.984 | 9.064 | 9.126 | 8.944 | 9.263 | 6 | 8 |
| first | S416-7 | long | 127 | 544 | 0 | 6.975 | 7.792 | 7.023 | 7.002 | 7.285 | 7.245 | 7 | 7 |
| first | S448-8 | short | 128 | 576 | 0 | 9.368 | 9.453 | 9.389 | 9.248 | 9.680 | 9.133 | 6 | 7 |
| first | S448-8 | long | 128 | 576 | 0 | 7.077 | 7.805 | 7.335 | 7.229 | 7.424 | 7.420 | 7 | 8 |
| first | S512-9 | short | 128 | 640 | 3 | 7.314 | 7.708 | 7.137 | 7.912 | 7.423 | 7.393 | 7 | 7 |
| first | S512-9 | long | 128 | 640 | 2 | 7.751 | 8.007 | 7.686 | 8.005 | 7.813 | 7.631 | 7 | 7 |
| first | S576-10 | short | 127 | 704 | 8 | 8.941 | 8.375 | 8.719 | 8.412 | 8.493 | 8.313 | 7 | 8 |
| first | S576-10 | long | 127 | 704 | 8 | 9.403 | 8.904 | 9.572 | 9.400 | 8.931 | 9.037 | 7 | 6 |
| first | S639-11 | short | 128 | 767 | 3 | 8.299 | 7.841 | 8.012 | 7.823 | 8.143 | 8.091 | 7 | 8 |
| first | S639-11 | long | 128 | 767 | 2 | 8.744 | 8.211 | 8.549 | 8.121 | 8.476 | 8.517 | 8 | 6 |
| first | S640-12 | short | 128 | 768 | 0 | 8.540 | 8.047 | 8.062 | 8.192 | 8.096 | 8.353 | 8 | 7 |
| first | S640-12 | long | 128 | 768 | 0 | 8.817 | 8.353 | 8.321 | 8.457 | 8.594 | 8.522 | 8 | 8 |
| first | S672-13 | short | 128 | 800 | 0 | 10.175 | 9.385 | 9.390 | 9.366 | 9.305 | 9.324 | 8 | 7 |
| first | S672-13 | long | 128 | 800 | 0 | 10.968 | 9.945 | 10.100 | 10.080 | 10.318 | 10.714 | 7 | 7 |
| first | S704-14 | short | 127 | 832 | 0 | 8.786 | 8.162 | 8.154 | 8.163 | 8.086 | 8.172 | 8 | 8 |
| first | S704-14 | long | 127 | 832 | 0 | 9.122 | 8.474 | 8.326 | 8.386 | 8.419 | 8.684 | 8 | 8 |
| first | S736-15 | short | 128 | 864 | 0 | 10.730 | 10.177 | 10.141 | 10.064 | 9.838 | 9.567 | 8 | 8 |
| first | S736-15 | long | 128 | 864 | 0 | 8.941 | 8.350 | 8.382 | 8.754 | 8.374 | 8.473 | 8 | 8 |
| first | S767-16 | short | 128 | 895 | 0 | 10.137 | 9.601 | 9.910 | 9.779 | 9.702 | 9.462 | 8 | 8 |
| first | S767-16 | long | 128 | 895 | 0 | 9.026 | 8.742 | 8.594 | 8.723 | 8.630 | 8.691 | 8 | 8 |
| second | S160-1 | short | 128 | 288 | 0 | 5.176 | 7.678 | 5.032 | 5.092 | 5.027 | 5.186 | 8 | 8 |
| second | S160-1 | long | 128 | 288 | 0 | 4.857 | 7.451 | 4.888 | 4.855 | 4.989 | 5.005 | 8 | 8 |
| second | S192-2 | short | 128 | 320 | 0 | 5.135 | 7.620 | 5.134 | 5.160 | 5.231 | 5.162 | 8 | 8 |
| second | S192-2 | long | 128 | 320 | 0 | 5.069 | 7.491 | 5.073 | 5.047 | 5.179 | 5.196 | 8 | 7 |
| second | S256-3 | short | 128 | 384 | 0 | 5.307 | 7.486 | 5.290 | 5.293 | 5.295 | 5.301 | 8 | 8 |
| second | S256-3 | long | 128 | 384 | 0 | 5.549 | 7.786 | 5.464 | 5.425 | 5.504 | 5.599 | 8 | 8 |
| second | S320-4 | short | 127 | 448 | 0 | 5.908 | 7.509 | 5.871 | 5.862 | 5.884 | 5.910 | 8 | 8 |
| second | S320-4 | long | 127 | 448 | 0 | 5.990 | 7.566 | 6.010 | 6.015 | 6.080 | 6.160 | 8 | 8 |
| second | S383-5 | short | 128 | 511 | 0 | 5.915 | 7.485 | 5.881 | 5.907 | 5.908 | 5.918 | 8 | 8 |
| second | S383-5 | long | 128 | 511 | 0 | 6.018 | 7.519 | 6.067 | 6.035 | 6.121 | 6.108 | 8 | 8 |
| second | S384-6 | short | 128 | 512 | 0 | 6.227 | 7.779 | 6.268 | 6.290 | 6.265 | 6.340 | 8 | 8 |
| second | S384-6 | long | 128 | 512 | 0 | 5.861 | 7.450 | 5.889 | 5.825 | 5.912 | 5.925 | 8 | 8 |
| second | S416-7 | short | 127 | 544 | 0 | 6.515 | 7.491 | 6.487 | 6.460 | 6.528 | 6.522 | 8 | 8 |
| second | S416-7 | long | 127 | 544 | 0 | 6.425 | 7.484 | 6.387 | 6.399 | 6.456 | 6.484 | 8 | 8 |
| second | S448-8 | short | 128 | 576 | 0 | 6.621 | 7.585 | 6.576 | 6.461 | 6.411 | 6.497 | 8 | 8 |
| second | S448-8 | long | 128 | 576 | 0 | 6.497 | 7.419 | 6.497 | 6.393 | 6.549 | 6.593 | 8 | 8 |
| second | S512-9 | short | 128 | 640 | 0 | 6.705 | 7.500 | 6.764 | 7.578 | 6.749 | 6.794 | 8 | 8 |
| second | S512-9 | long | 128 | 640 | 0 | 6.651 | 7.589 | 6.744 | 7.485 | 6.870 | 6.802 | 8 | 8 |
| second | S576-10 | short | 128 | 704 | 0 | 7.396 | 7.543 | 7.265 | 7.504 | 7.290 | 7.309 | 8 | 8 |
| second | S576-10 | long | 128 | 704 | 0 | 7.354 | 7.513 | 7.242 | 7.417 | 7.321 | 7.357 | 8 | 8 |
| second | S639-11 | short | 128 | 767 | 0 | 7.719 | 7.811 | 7.673 | 7.640 | 7.692 | 7.718 | 8 | 6 |
| second | S639-11 | long | 128 | 767 | 0 | 7.350 | 7.419 | 7.349 | 7.455 | 7.426 | 7.468 | 8 | 8 |
| second | S640-12 | short | 126 | 768 | 0 | 7.886 | 7.617 | 7.602 | 7.518 | 7.618 | 7.489 | 8 | 8 |
| second | S640-12 | long | 126 | 768 | 0 | 7.704 | 7.570 | 7.595 | 7.441 | 7.580 | 7.543 | 8 | 8 |
| second | S672-13 | short | 128 | 800 | 0 | 8.055 | 7.581 | 7.711 | 7.617 | 7.602 | 7.497 | 8 | 8 |
| second | S672-13 | long | 128 | 800 | 0 | 7.773 | 7.468 | 7.423 | 7.422 | 7.451 | 7.410 | 8 | 8 |
| second | S704-14 | short | 128 | 832 | 0 | 8.291 | 7.685 | 7.783 | 7.774 | 7.857 | 7.982 | 7 | 7 |
| second | S704-14 | long | 128 | 832 | 0 | 8.185 | 7.519 | 7.633 | 7.685 | 7.673 | 7.745 | 8 | 8 |
| second | S736-15 | short | 128 | 864 | 0 | 8.097 | 7.716 | 7.812 | 7.865 | 7.715 | 7.766 | 8 | 8 |
| second | S736-15 | long | 128 | 864 | 0 | 7.970 | 7.625 | 7.538 | 7.544 | 7.520 | 7.607 | 8 | 8 |
| second | S767-16 | short | 128 | 895 | 0 | 8.104 | 7.945 | 7.874 | 7.756 | 7.750 | 7.838 | 8 | 8 |
| second | S767-16 | long | 128 | 895 | 0 | 8.288 | 7.629 | 7.739 | 7.718 | 7.720 | 7.780 | 8 | 8 |

### Extra misses

Same means the ordered CPU and GPU assignments match the faster control for that measurement. All times are milliseconds.

| Session | Batch | Pass | Fit | Policy | GPU | Best | Best ms | Time | Excess | Same |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | S160-1 | long | 110208 | switch640 | 64 | flex8 | 5.976 | 6.640 | +11.114% | yes |
| first | S192-2 | short | 110204 | switch640 | 128 | flex8 | 7.782 | 8.615 | +10.714% | yes |
| first | S192-2 | short | 110208 | switch640 | 128 | fixedaxes | 12.122 | 13.626 | +12.401% | no |
| first | S192-2 | short | 110208 | calrepeat | 128 | fixedrepeat | 10.791 | 12.745 | +18.107% | no |
| first | S192-2 | short | 110208 | directrepeat | 128 | fixedrepeat | 10.791 | 13.488 | +25.001% | no |
| first | S192-2 | short | 110208 | switchrepeat | 128 | fixedrepeat | 10.791 | 12.938 | +19.902% | no |
| first | S192-2 | short | 110202 | calibrated | 128 | flex8 | 5.172 | 5.744 | +11.061% | yes |
| first | S192-2 | long | 110205 | direct256 | 128 | flex8 | 6.881 | 7.705 | +11.978% | yes |
| first | S192-2 | long | 110205 | switch640 | 128 | flex8 | 6.881 | 7.727 | +12.296% | yes |
| first | S192-2 | long | 110201 | switchrepeat | 128 | fixedrepeat | 9.489 | 11.074 | +16.714% | no |
| first | S256-3 | short | 110207 | calrepeat | 128 | flexrepeat | 7.135 | 8.047 | +12.779% | yes |
| first | S256-3 | short | 110207 | directrepeat | 128 | flexrepeat | 7.135 | 8.332 | +16.772% | yes |
| first | S256-3 | short | 110207 | switchrepeat | 128 | flexrepeat | 7.135 | 8.702 | +21.954% | yes |
| first | S256-3 | short | 110208 | calibrated | 128 | flex8 | 10.211 | 11.320 | +10.857% | yes |
| first | S256-3 | short | 110208 | switch640 | 128 | flex8 | 10.211 | 12.201 | +19.486% | yes |
| first | S256-3 | short | 110202 | switch640 | 128 | flex8 | 5.960 | 6.638 | +11.384% | yes |
| first | S256-3 | short | 110202 | directrepeat | 128 | flexrepeat | 6.081 | 6.725 | +10.596% | yes |
| first | S256-3 | long | 110207 | calibrated | 128 | flex8 | 5.062 | 5.571 | +10.049% | yes |
| first | S256-3 | long | 110201 | switchrepeat | 128 | flexrepeat | 6.329 | 6.998 | +10.560% | yes |
| first | S320-4 | short | 110202 | switchrepeat | 128 | flexrepeat | 7.486 | 8.294 | +10.788% | yes |
| first | S320-4 | short | 110203 | direct256 | 128 | flex8 | 6.737 | 7.502 | +11.357% | yes |
| first | S320-4 | long | 110206 | direct256 | 128 | flex8 | 6.635 | 7.371 | +11.087% | yes |
| first | S320-4 | long | 110207 | calibrated | 128 | flex8 | 13.490 | 16.721 | +23.954% | yes |
| first | S320-4 | long | 110207 | calrepeat | 128 | fixedrepeat | 12.315 | 18.969 | +54.028% | no |
| first | S320-4 | long | 110207 | directrepeat | 128 | fixedrepeat | 12.315 | 19.320 | +56.878% | no |
| first | S320-4 | long | 110207 | switchrepeat | 128 | fixedrepeat | 12.315 | 17.845 | +44.903% | no |
| first | S383-5 | short | 110208 | switch640 | 128 | fixedaxes | 9.389 | 10.767 | +14.677% | no |
| first | S383-5 | long | 110204 | direct256 | 128 | fixedaxes | 12.852 | 14.884 | +15.810% | no |
| first | S383-5 | long | 110204 | calrepeat | 128 | fixedrepeat | 11.664 | 15.963 | +36.860% | no |
| first | S383-5 | long | 110204 | directrepeat | 128 | fixedrepeat | 11.664 | 13.996 | +19.992% | no |
| first | S383-5 | long | 110204 | switchrepeat | 128 | fixedrepeat | 11.664 | 13.645 | +16.984% | no |
| first | S383-5 | long | 110201 | calibrated | 128 | fixedaxes | 11.125 | 13.099 | +17.739% | no |
| first | S383-5 | long | 110201 | calrepeat | 128 | fixedrepeat | 10.935 | 14.808 | +35.423% | no |
| first | S384-6 | short | 110208 | calibrated | 128 | flex8 | 7.395 | 8.511 | +15.092% | yes |
| first | S384-6 | short | 110208 | direct256 | 128 | flex8 | 7.395 | 8.185 | +10.676% | yes |
| first | S384-6 | short | 110201 | calrepeat | 128 | flexrepeat | 7.429 | 8.262 | +11.210% | yes |
| first | S384-6 | short | 110201 | directrepeat | 128 | flexrepeat | 7.429 | 8.379 | +12.776% | yes |
| first | S384-6 | short | 110201 | switchrepeat | 128 | flexrepeat | 7.429 | 8.354 | +12.447% | yes |
| first | S384-6 | long | 110204 | calibrated | 128 | fixedaxes | 8.161 | 9.168 | +12.337% | no |
| first | S384-6 | long | 110205 | calibrated | 128 | flex8 | 5.870 | 6.555 | +11.669% | yes |
| first | S416-7 | short | 110204 | calibrated | 64 | fixedaxes | 8.531 | 9.732 | +14.074% | no |
| first | S416-7 | short | 110204 | switch640 | 64 | fixedaxes | 8.531 | 9.529 | +11.702% | no |
| first | S416-7 | short | 110204 | directrepeat | 64 | fixedrepeat | 8.652 | 9.567 | +10.581% | no |
| first | S416-7 | short | 110204 | switchrepeat | 64 | fixedrepeat | 8.652 | 10.559 | +22.050% | no |
| first | S416-7 | short | 110201 | calibrated | 64 | fixedaxes | 8.337 | 9.560 | +14.671% | no |
| first | S416-7 | short | 110201 | direct256 | 64 | fixedaxes | 8.337 | 9.270 | +11.187% | no |
| first | S416-7 | short | 110201 | switch640 | 64 | fixedaxes | 8.337 | 9.251 | +10.967% | no |
| first | S416-7 | short | 110201 | directrepeat | 64 | fixedrepeat | 8.347 | 9.209 | +10.326% | no |
| first | S416-7 | long | 110201 | calibrated | 64 | fixedaxes | 8.692 | 10.796 | +24.204% | no |
| first | S416-7 | long | 110201 | switch640 | 64 | fixedaxes | 8.692 | 9.586 | +10.279% | no |
| first | S416-7 | long | 110201 | calrepeat | 64 | fixedrepeat | 8.853 | 10.464 | +18.187% | no |
| first | S448-8 | short | 110204 | calibrated | 128 | fixedaxes | 8.982 | 10.693 | +19.057% | no |
| first | S448-8 | short | 110204 | direct256 | 128 | fixedaxes | 8.982 | 10.002 | +11.361% | no |
| first | S448-8 | short | 110204 | switch640 | 128 | fixedaxes | 8.982 | 11.398 | +26.899% | no |
| first | S448-8 | short | 110204 | directrepeat | 128 | flexrepeat | 9.461 | 11.642 | +23.045% | yes |
| first | S448-8 | short | 110204 | switchrepeat | 128 | flexrepeat | 9.461 | 10.840 | +14.575% | yes |
| first | S448-8 | short | 110207 | calibrated | 128 | flex8 | 12.539 | 14.765 | +17.752% | yes |
| first | S448-8 | short | 110207 | direct256 | 128 | flex8 | 12.539 | 15.393 | +22.761% | yes |
| first | S448-8 | short | 110207 | directrepeat | 128 | flexrepeat | 11.430 | 13.254 | +15.960% | yes |
| first | S448-8 | short | 110203 | calrepeat | 128 | fixedrepeat | 9.830 | 11.359 | +15.562% | no |
| first | S448-8 | long | 110204 | calibrated | 128 | fixedaxes | 9.174 | 10.681 | +16.423% | no |
| first | S512-9 | short | 110204 | switch640 | 256 | flex8 | 7.098 | 8.102 | +14.149% | no |
| first | S512-9 | short | 110207 | calibrated | 256 | flex8 | 6.174 | 7.407 | +19.975% | no |
| first | S512-9 | short | 110207 | switch640 | 256 | flex8 | 6.174 | 7.358 | +19.176% | no |
| first | S512-9 | short | 110207 | calrepeat | 256 | flexrepeat | 6.221 | 7.225 | +16.129% | no |
| first | S512-9 | short | 110207 | switchrepeat | 256 | flexrepeat | 6.221 | 7.296 | +17.274% | no |
| first | S512-9 | short | 110208 | switch640 | 256 | flex8 | 7.960 | 8.890 | +11.677% | no |
| first | S512-9 | long | 110204 | calrepeat | 256 | flexrepeat | 7.391 | 8.317 | +12.527% | no |
| first | S512-9 | long | 110205 | switch640 | 256 | flex8 | 6.501 | 7.685 | +18.226% | no |
| first | S512-9 | long | 110205 | switchrepeat | 256 | flexrepeat | 6.611 | 7.728 | +16.899% | no |
| first | S512-9 | long | 110207 | switch640 | 256 | flex8 | 6.534 | 7.744 | +18.510% | no |
| first | S512-9 | long | 110207 | switchrepeat | 256 | flexrepeat | 6.712 | 7.387 | +10.048% | no |
| first | S512-9 | long | 110201 | calibrated | 256 | fixedaxes | 9.580 | 10.631 | +10.978% | yes |
| first | S512-9 | long | 110201 | directrepeat | 128 | fixedrepeat | 9.177 | 10.118 | +10.258% | no |
| first | S576-10 | short | 110204 | calibrated | 128 | fixedaxes | 8.710 | 9.874 | +13.369% | no |
| first | S576-10 | short | 110204 | direct256 | 64 | fixedaxes | 8.710 | 9.587 | +10.070% | no |
| first | S576-10 | short | 110204 | directrepeat | 64 | fixedrepeat | 8.824 | 9.871 | +11.854% | no |
| first | S576-10 | short | 110207 | direct256 | 64 | fixedaxes | 7.144 | 8.261 | +15.621% | no |
| first | S576-10 | short | 110202 | directrepeat | 64 | fixedrepeat | 7.898 | 9.334 | +18.188% | no |
| first | S576-10 | short | 110202 | switchrepeat | 256 | fixedrepeat | 7.898 | 9.560 | +21.044% | yes |
| first | S576-10 | long | 110204 | direct256 | 64 | fixedaxes | 13.906 | 16.151 | +16.145% | no |
| first | S576-10 | long | 110201 | switch640 | 256 | flex8 | 10.779 | 14.221 | +31.938% | no |
| first | S576-10 | long | 110201 | directrepeat | 64 | fixedrepeat | 9.581 | 11.913 | +24.336% | no |
| first | S576-10 | long | 110202 | calrepeat | 128 | fixedrepeat | 7.401 | 8.329 | +12.545% | no |
| first | S576-10 | long | 110203 | calibrated | 128 | fixedaxes | 8.274 | 9.799 | +18.433% | no |
| first | S576-10 | long | 110203 | direct256 | 64 | fixedaxes | 8.274 | 9.304 | +12.451% | no |
| first | S576-10 | long | 110203 | calrepeat | 128 | fixedrepeat | 8.083 | 9.071 | +12.220% | no |
| first | S576-10 | long | 110203 | directrepeat | 64 | fixedrepeat | 8.083 | 9.381 | +16.058% | no |
| first | S639-11 | short | 110206 | directrepeat | 128 | fixedrepeat | 7.602 | 8.425 | +10.821% | no |
| first | S639-11 | short | 110207 | calibrated | 256 | fixedaxes | 7.916 | 9.136 | +15.419% | yes |
| first | S639-11 | long | 110205 | directrepeat | 128 | fixedrepeat | 7.610 | 8.392 | +10.275% | no |
| first | S639-11 | long | 110208 | direct256 | 128 | fixedaxes | 8.076 | 9.144 | +13.229% | no |
| first | S639-11 | long | 110208 | calrepeat | 128 | fixedrepeat | 8.356 | 9.227 | +10.428% | no |
| first | S639-11 | long | 110202 | calrepeat | 128 | fixedrepeat | 7.291 | 8.152 | +11.816% | no |
| first | S640-12 | short | 110201 | calrepeat | 256 | fixedrepeat | 8.335 | 9.238 | +10.836% | yes |
| first | S640-12 | long | 110204 | switch640 | 256 | fixedaxes | 8.340 | 9.180 | +10.072% | yes |
| first | S640-12 | long | 110207 | switchrepeat | 256 | fixedrepeat | 10.381 | 11.680 | +12.520% | yes |
| first | S640-12 | long | 110208 | switchrepeat | 256 | fixedrepeat | 8.475 | 9.499 | +12.084% | yes |
| first | S672-13 | short | 110205 | direct256 | 256 | fixedaxes | 11.185 | 12.370 | +10.595% | yes |
| first | S672-13 | short | 110206 | calrepeat | 256 | fixedrepeat | 8.314 | 9.806 | +17.936% | yes |
| first | S672-13 | long | 110204 | calibrated | 256 | fixedaxes | 17.505 | 20.750 | +18.535% | yes |
| first | S672-13 | long | 110204 | calrepeat | 256 | flexrepeat | 18.711 | 22.077 | +17.987% | no |
| first | S736-15 | short | 110206 | switchrepeat | 256 | fixedrepeat | 8.211 | 9.204 | +12.095% | yes |
| first | S736-15 | short | 110203 | direct256 | 256 | fixedaxes | 9.092 | 10.448 | +14.915% | yes |
| first | S736-15 | long | 110201 | switch640 | 256 | fixedaxes | 11.583 | 13.715 | +18.408% | yes |
| first | S767-16 | short | 110208 | direct256 | 256 | flex8 | 14.419 | 16.970 | +17.694% | no |
| first | S767-16 | long | 110206 | switch640 | 256 | fixedaxes | 9.397 | 10.776 | +14.677% | yes |
| first | S767-16 | long | 110206 | switchrepeat | 256 | fixedrepeat | 8.735 | 11.247 | +28.755% | yes |
| second | S160-1 | short | 110204 | switchrepeat | 128 | flexrepeat | 5.552 | 6.165 | +11.045% | yes |
| second | S192-2 | long | 110206 | calrepeat | 128 | flexrepeat | 4.954 | 5.620 | +13.436% | yes |
| second | S192-2 | long | 110206 | directrepeat | 128 | flexrepeat | 4.954 | 5.536 | +11.744% | yes |
| second | S384-6 | short | 110205 | direct256 | 128 | flex8 | 6.188 | 6.817 | +10.175% | yes |
| second | S512-9 | short | 110203 | switch640 | 256 | flex8 | 6.349 | 7.591 | +19.551% | no |
| second | S512-9 | short | 110203 | switchrepeat | 256 | flexrepeat | 6.317 | 7.536 | +19.286% | no |
| second | S512-9 | short | 110202 | switch640 | 256 | flex8 | 6.843 | 7.797 | +13.945% | no |
| second | S512-9 | short | 110201 | switch640 | 256 | flex8 | 6.758 | 7.633 | +12.947% | no |
| second | S512-9 | short | 110208 | switch640 | 256 | flex8 | 6.545 | 7.506 | +14.678% | no |
| second | S512-9 | short | 110208 | switchrepeat | 256 | flexrepeat | 6.513 | 7.633 | +17.195% | no |
| second | S512-9 | short | 110207 | switch640 | 256 | flex8 | 6.263 | 7.080 | +13.052% | no |
| second | S512-9 | short | 110207 | switchrepeat | 256 | flexrepeat | 6.567 | 7.298 | +11.121% | no |
| second | S512-9 | short | 110205 | switch640 | 256 | flex8 | 6.471 | 7.650 | +18.224% | no |
| second | S512-9 | short | 110205 | switchrepeat | 256 | flexrepeat | 6.390 | 7.690 | +20.336% | no |
| second | S512-9 | long | 110203 | switch640 | 256 | flex8 | 6.393 | 7.110 | +11.210% | no |
| second | S512-9 | long | 110203 | switchrepeat | 256 | flexrepeat | 6.276 | 7.110 | +13.297% | no |
| second | S512-9 | long | 110202 | switch640 | 256 | flex8 | 6.401 | 7.201 | +12.485% | no |
| second | S512-9 | long | 110202 | switchrepeat | 256 | flexrepeat | 6.427 | 7.269 | +13.105% | no |
| second | S512-9 | long | 110201 | switch640 | 256 | flex8 | 6.523 | 7.472 | +14.537% | no |
| second | S512-9 | long | 110201 | switchrepeat | 256 | flexrepeat | 6.452 | 7.505 | +16.310% | no |
| second | S512-9 | long | 110208 | switch640 | 256 | flex8 | 7.049 | 7.857 | +11.449% | no |
| second | S512-9 | long | 110207 | switchrepeat | 256 | flexrepeat | 6.597 | 8.033 | +21.766% | no |
| second | S512-9 | long | 110206 | switch640 | 256 | flex8 | 6.718 | 7.558 | +12.497% | no |
| second | S512-9 | long | 110206 | switchrepeat | 256 | flexrepeat | 6.946 | 8.272 | +19.089% | no |
| second | S512-9 | long | 110205 | switch640 | 256 | flex8 | 6.446 | 7.582 | +17.633% | no |
| second | S512-9 | long | 110205 | switchrepeat | 256 | flexrepeat | 6.514 | 7.649 | +17.427% | no |
| second | S512-9 | long | 110204 | switch640 | 256 | flex8 | 6.869 | 7.767 | +13.077% | no |
| second | S512-9 | long | 110204 | switchrepeat | 256 | flexrepeat | 7.030 | 7.922 | +12.687% | no |
| second | S639-11 | short | 110202 | calrepeat | 128 | fixedrepeat | 7.598 | 8.383 | +10.329% | no |
| second | S639-11 | short | 110206 | calrepeat | 128 | flexrepeat | 7.171 | 7.909 | +10.289% | yes |
| second | S639-11 | short | 110206 | switchrepeat | 256 | flexrepeat | 7.171 | 8.083 | +12.721% | no |
| second | S672-13 | short | 110206 | switchrepeat | 256 | fixedrepeat | 7.356 | 8.194 | +11.392% | yes |
| second | S704-14 | short | 110206 | calibrated | 256 | fixedaxes | 8.838 | 10.665 | +20.669% | yes |
| second | S704-14 | short | 110206 | direct256 | 256 | fixedaxes | 8.838 | 10.142 | +14.754% | yes |
| second | S704-14 | short | 110206 | switch640 | 256 | fixedaxes | 8.838 | 9.768 | +10.524% | yes |
| second | S704-14 | short | 110206 | calrepeat | 256 | flexrepeat | 10.031 | 11.277 | +12.417% | no |
| second | S767-16 | long | 110205 | switch640 | 256 | fixedaxes | 7.666 | 8.538 | +11.372% | yes |

## Transfer batches

Q and L count wall scores at most five and 15. Each entry averages eight fit medians. The last two columns count adaptive pairs inside the ceiling on original and repeat.

| Session | Batch | Pass | Q | L | Changed | Flex8 | FixedAxes | Direct | Switch | Paid | Repeat | Inside | Rep |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | Pure slalom | short | 0 | 2048 | 0 | 16.600 | 15.273 | 15.108 | 15.342 | 14.966 | 14.902 | 8 | 8 |
| first | Pure slalom | long | 0 | 2048 | 0 | 18.190 | 16.551 | 16.303 | 16.517 | 16.792 | 16.342 | 8 | 8 |
| first | Half forks | short | 0 | 1024 | 0 | 11.681 | 10.730 | 10.715 | 10.700 | 10.911 | 10.739 | 8 | 8 |
| first | Half forks | long | 0 | 1024 | 0 | 12.874 | 11.852 | 11.683 | 11.465 | 11.742 | 11.988 | 7 | 6 |
| first | Low 64 | short | 64 | 1792 | 0 | 14.598 | 13.110 | 13.170 | 13.257 | 13.052 | 13.139 | 8 | 8 |
| first | Low 64 | long | 64 | 1792 | 0 | 15.660 | 14.273 | 14.593 | 14.639 | 14.789 | 14.726 | 8 | 8 |
| first | Low 192 | short | 191 | 576 | 0 | 8.198 | 8.567 | 8.266 | 8.373 | 8.362 | 8.348 | 7 | 7 |
| first | Low 192 | long | 191 | 576 | 0 | 7.053 | 7.938 | 7.028 | 7.033 | 7.141 | 7.026 | 8 | 8 |
| first | Edge 255 | short | 255 | 1791 | 0 | 15.237 | 15.199 | 15.468 | 15.623 | 15.691 | 15.457 | 8 | 8 |
| first | Edge 255 | long | 255 | 1791 | 0 | 14.168 | 13.653 | 13.578 | 13.686 | 13.605 | 13.773 | 8 | 8 |
| first | Edge 256 | short | 256 | 1792 | 0 | 13.073 | 13.098 | 13.118 | 13.075 | 13.099 | 12.883 | 8 | 8 |
| first | Edge 256 | long | 256 | 1792 | 0 | 14.567 | 14.429 | 14.374 | 14.487 | 14.592 | 14.558 | 8 | 8 |
| first | Islands 448 | short | 448 | 1248 | 0 | 9.662 | 10.154 | 9.436 | 9.521 | 9.556 | 9.506 | 8 | 8 |
| first | Islands 448 | long | 448 | 1248 | 0 | 11.564 | 11.672 | 11.148 | 10.873 | 10.486 | 11.286 | 8 | 8 |
| first | Balanced | short | 1021 | 1536 | 0 | 8.941 | 9.820 | 9.020 | 8.928 | 8.708 | 8.761 | 8 | 8 |
| first | Balanced | long | 1021 | 1536 | 0 | 9.480 | 10.257 | 9.299 | 9.400 | 9.352 | 9.419 | 8 | 8 |
| second | Pure slalom | short | 0 | 2048 | 0 | 14.103 | 12.718 | 12.882 | 12.802 | 12.916 | 12.809 | 8 | 8 |
| second | Pure slalom | long | 0 | 2048 | 0 | 14.677 | 13.514 | 13.648 | 13.452 | 13.681 | 13.540 | 8 | 8 |
| second | Half forks | short | 0 | 1024 | 0 | 9.405 | 10.018 | 10.090 | 10.093 | 10.074 | 10.107 | 5 | 3 |
| second | Half forks | long | 0 | 1024 | 0 | 9.192 | 10.099 | 10.010 | 10.043 | 10.086 | 10.029 | 4 | 3 |
| second | Low 64 | short | 63 | 1792 | 0 | 13.482 | 11.656 | 12.033 | 11.705 | 12.094 | 12.255 | 7 | 8 |
| second | Low 64 | long | 63 | 1792 | 0 | 13.284 | 11.629 | 11.641 | 11.475 | 11.475 | 11.657 | 8 | 7 |
| second | Low 192 | short | 191 | 576 | 0 | 6.283 | 7.446 | 6.242 | 6.286 | 6.352 | 6.361 | 8 | 7 |
| second | Low 192 | long | 191 | 576 | 0 | 6.206 | 7.423 | 6.200 | 6.195 | 6.368 | 6.322 | 8 | 8 |
| second | Edge 255 | short | 255 | 1791 | 0 | 11.978 | 11.337 | 11.413 | 11.495 | 11.595 | 11.558 | 7 | 8 |
| second | Edge 255 | long | 255 | 1791 | 0 | 11.888 | 11.565 | 11.481 | 11.315 | 11.515 | 11.548 | 8 | 8 |
| second | Edge 256 | short | 256 | 1792 | 0 | 12.091 | 12.191 | 12.337 | 12.177 | 12.384 | 12.371 | 7 | 8 |
| second | Edge 256 | long | 256 | 1792 | 0 | 11.540 | 11.406 | 11.602 | 11.564 | 11.722 | 11.850 | 8 | 7 |
| second | Islands 448 | short | 448 | 1248 | 0 | 8.024 | 8.322 | 7.773 | 7.756 | 7.808 | 7.808 | 8 | 8 |
| second | Islands 448 | long | 448 | 1248 | 0 | 8.674 | 8.707 | 8.195 | 7.988 | 8.108 | 8.240 | 8 | 8 |
| second | Balanced | short | 1021 | 1536 | 0 | 8.335 | 8.767 | 8.023 | 8.041 | 8.090 | 8.015 | 8 | 8 |
| second | Balanced | long | 1021 | 1536 | 0 | 8.410 | 8.714 | 8.117 | 7.984 | 8.079 | 8.027 | 8 | 8 |

### Transfer misses

Same means the ordered CPU and GPU assignments match the faster control for that measurement. All times are milliseconds.

| Session | Batch | Pass | Fit | Policy | GPU | Best | Best ms | Time | Excess | Same |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | Half forks | short | 110202 | directrepeat | 256 | fixedrepeat | 10.121 | 11.244 | +11.096% | yes |
| first | Half forks | long | 110205 | switchrepeat | 256 | fixedrepeat | 12.086 | 13.688 | +13.258% | yes |
| first | Half forks | long | 110207 | calrepeat | 256 | flexrepeat | 8.624 | 9.802 | +13.658% | no |
| first | Half forks | long | 110207 | directrepeat | 256 | flexrepeat | 8.624 | 9.670 | +12.127% | no |
| first | Half forks | long | 110207 | switchrepeat | 256 | flexrepeat | 8.624 | 9.650 | +11.890% | no |
| first | Half forks | long | 110208 | calrepeat | 256 | fixedrepeat | 10.556 | 11.929 | +13.008% | yes |
| first | Half forks | long | 110203 | calibrated | 256 | flex8 | 8.991 | 10.091 | +12.224% | no |
| first | Half forks | long | 110203 | switch640 | 256 | flex8 | 8.991 | 9.976 | +10.952% | no |
| first | Low 192 | short | 110204 | direct256 | 128 | fixedaxes | 8.938 | 10.036 | +12.294% | no |
| first | Low 192 | short | 110204 | directrepeat | 128 | fixedrepeat | 8.937 | 10.435 | +16.765% | no |
| first | Low 192 | short | 110208 | calibrated | 128 | flex8 | 13.084 | 14.975 | +14.456% | yes |
| first | Low 192 | short | 110208 | switch640 | 128 | flex8 | 13.084 | 14.585 | +11.476% | yes |
| first | Low 192 | short | 110202 | calrepeat | 128 | flexrepeat | 6.700 | 8.157 | +21.732% | yes |
| first | Low 192 | short | 110202 | directrepeat | 128 | flexrepeat | 6.700 | 7.769 | +15.952% | yes |
| first | Low 192 | long | 110201 | switchrepeat | 128 | fixedrepeat | 9.956 | 11.831 | +18.837% | no |
| first | Edge 255 | short | 110207 | switchrepeat | 256 | fixedrepeat | 18.510 | 21.218 | +14.635% | yes |
| first | Edge 255 | short | 110208 | switch640 | 256 | fixedaxes | 18.970 | 21.131 | +11.391% | yes |
| first | Edge 255 | short | 110203 | switchrepeat | 256 | flexrepeat | 15.824 | 17.451 | +10.279% | no |
| first | Edge 256 | short | 110203 | directrepeat | 256 | flexrepeat | 11.022 | 12.175 | +10.452% | yes |
| first | Edge 256 | short | 110203 | switchrepeat | 256 | flexrepeat | 11.022 | 12.449 | +12.940% | yes |
| first | Edge 256 | long | 110207 | switchrepeat | 256 | fixedrepeat | 17.946 | 20.269 | +12.940% | yes |
| first | Islands 448 | long | 110204 | direct256 | 448 | flex8 | 19.920 | 22.387 | +12.382% | yes |
| second | Pure slalom | long | 110205 | direct256 | 256 | fixedaxes | 13.536 | 14.943 | +10.394% | yes |
| second | Half forks | short | 110203 | calrepeat | 256 | flexrepeat | 8.938 | 10.056 | +12.508% | no |
| second | Half forks | short | 110203 | directrepeat | 256 | flexrepeat | 8.938 | 9.966 | +11.503% | no |
| second | Half forks | short | 110203 | switchrepeat | 256 | flexrepeat | 8.938 | 10.216 | +14.299% | no |
| second | Half forks | short | 110202 | calibrated | 256 | flex8 | 8.611 | 9.793 | +13.734% | no |
| second | Half forks | short | 110202 | direct256 | 256 | flex8 | 8.611 | 9.664 | +12.228% | no |
| second | Half forks | short | 110202 | switch640 | 256 | flex8 | 8.611 | 9.656 | +12.141% | no |
| second | Half forks | short | 110202 | calrepeat | 256 | flexrepeat | 8.582 | 9.583 | +11.663% | no |
| second | Half forks | short | 110202 | directrepeat | 256 | flexrepeat | 8.582 | 9.681 | +12.805% | no |
| second | Half forks | short | 110202 | switchrepeat | 256 | flexrepeat | 8.582 | 9.674 | +12.720% | no |
| second | Half forks | short | 110208 | calibrated | 256 | flex8 | 9.076 | 10.382 | +14.390% | no |
| second | Half forks | short | 110208 | direct256 | 256 | flex8 | 9.076 | 10.395 | +14.540% | no |
| second | Half forks | short | 110208 | switch640 | 256 | flex8 | 9.076 | 10.407 | +14.668% | no |
| second | Half forks | short | 110208 | calrepeat | 256 | flexrepeat | 9.107 | 10.655 | +17.008% | no |
| second | Half forks | short | 110208 | directrepeat | 256 | flexrepeat | 9.107 | 10.555 | +15.900% | no |
| second | Half forks | short | 110208 | switchrepeat | 256 | flexrepeat | 9.107 | 10.402 | +14.230% | no |
| second | Half forks | short | 110207 | calibrated | 256 | flex8 | 8.360 | 9.605 | +14.888% | no |
| second | Half forks | short | 110207 | direct256 | 256 | flex8 | 8.360 | 9.746 | +16.579% | no |
| second | Half forks | short | 110207 | switch640 | 256 | flex8 | 8.360 | 9.708 | +16.120% | no |
| second | Half forks | short | 110207 | calrepeat | 256 | flexrepeat | 8.294 | 9.880 | +19.118% | no |
| second | Half forks | short | 110207 | directrepeat | 256 | flexrepeat | 8.294 | 9.597 | +15.699% | no |
| second | Half forks | short | 110207 | switchrepeat | 256 | flexrepeat | 8.294 | 9.676 | +16.663% | no |
| second | Half forks | short | 110204 | calrepeat | 256 | flexrepeat | 9.360 | 10.378 | +10.885% | no |
| second | Half forks | short | 110204 | directrepeat | 256 | flexrepeat | 9.360 | 10.427 | +11.408% | no |
| second | Half forks | long | 110203 | directrepeat | 256 | flexrepeat | 9.200 | 10.151 | +10.334% | no |
| second | Half forks | long | 110202 | calibrated | 256 | flex8 | 8.605 | 9.851 | +14.477% | no |
| second | Half forks | long | 110202 | direct256 | 256 | flex8 | 8.605 | 9.638 | +12.003% | no |
| second | Half forks | long | 110202 | switch640 | 256 | flex8 | 8.605 | 9.753 | +13.343% | no |
| second | Half forks | long | 110202 | calrepeat | 256 | flexrepeat | 8.601 | 9.720 | +13.006% | no |
| second | Half forks | long | 110202 | directrepeat | 256 | flexrepeat | 8.601 | 9.659 | +12.307% | no |
| second | Half forks | long | 110202 | switchrepeat | 256 | flexrepeat | 8.601 | 9.685 | +12.609% | no |
| second | Half forks | long | 110201 | directrepeat | 256 | flexrepeat | 8.988 | 10.091 | +12.268% | no |
| second | Half forks | long | 110208 | calibrated | 256 | flex8 | 9.391 | 10.612 | +13.009% | no |
| second | Half forks | long | 110208 | direct256 | 256 | flex8 | 9.391 | 10.394 | +10.686% | no |
| second | Half forks | long | 110208 | switch640 | 256 | flex8 | 9.391 | 10.410 | +10.858% | no |
| second | Half forks | long | 110208 | calrepeat | 256 | flexrepeat | 9.486 | 10.489 | +10.576% | no |
| second | Half forks | long | 110208 | switchrepeat | 256 | flexrepeat | 9.486 | 10.479 | +10.478% | no |
| second | Half forks | long | 110207 | calrepeat | 256 | flexrepeat | 8.394 | 9.859 | +17.449% | no |
| second | Half forks | long | 110207 | directrepeat | 256 | flexrepeat | 8.394 | 9.440 | +12.460% | no |
| second | Half forks | long | 110207 | switchrepeat | 256 | flexrepeat | 8.394 | 9.763 | +16.304% | no |
| second | Half forks | long | 110206 | directrepeat | 256 | fixedrepeat | 8.917 | 9.816 | +10.081% | yes |
| second | Half forks | long | 110206 | switchrepeat | 256 | fixedrepeat | 8.917 | 9.849 | +10.446% | yes |
| second | Half forks | long | 110205 | calibrated | 256 | flex8 | 8.723 | 10.350 | +18.661% | no |
| second | Half forks | long | 110205 | direct256 | 256 | flex8 | 8.723 | 10.116 | +15.975% | no |
| second | Half forks | long | 110205 | switch640 | 256 | flex8 | 8.723 | 10.428 | +19.556% | no |
| second | Half forks | long | 110205 | calrepeat | 256 | flexrepeat | 8.854 | 10.402 | +17.478% | no |
| second | Half forks | long | 110205 | directrepeat | 256 | flexrepeat | 8.854 | 10.308 | +16.419% | no |
| second | Half forks | long | 110205 | switchrepeat | 256 | flexrepeat | 8.854 | 10.309 | +16.430% | no |
| second | Half forks | long | 110204 | calibrated | 256 | flex8 | 9.431 | 10.721 | +13.678% | no |
| second | Half forks | long | 110204 | direct256 | 256 | flex8 | 9.431 | 10.535 | +11.706% | no |
| second | Half forks | long | 110204 | switch640 | 256 | flex8 | 9.431 | 10.580 | +12.183% | no |
| second | Half forks | long | 110204 | calrepeat | 256 | flexrepeat | 9.370 | 10.637 | +13.521% | no |
| second | Half forks | long | 110204 | directrepeat | 256 | flexrepeat | 9.370 | 10.468 | +11.714% | no |
| second | Half forks | long | 110204 | switchrepeat | 256 | flexrepeat | 9.370 | 10.540 | +12.486% | no |
| second | Low 64 | short | 110204 | calibrated | 256 | fixedaxes | 11.429 | 13.372 | +16.998% | yes |
| second | Low 64 | short | 110204 | direct256 | 256 | fixedaxes | 11.429 | 12.662 | +10.790% | yes |
| second | Low 64 | long | 110202 | calrepeat | 256 | fixedrepeat | 11.928 | 13.401 | +12.353% | yes |
| second | Low 64 | long | 110205 | switchrepeat | 256 | fixedrepeat | 10.523 | 12.144 | +15.405% | yes |
| second | Low 192 | short | 110205 | calrepeat | 128 | flexrepeat | 6.374 | 7.235 | +13.499% | yes |
| second | Edge 255 | short | 110201 | calibrated | 256 | fixedaxes | 10.760 | 12.238 | +13.739% | yes |
| second | Edge 255 | short | 110207 | switchrepeat | 256 | flexrepeat | 12.248 | 14.056 | +14.761% | no |
| second | Edge 256 | short | 110203 | calibrated | 256 | flex8 | 10.601 | 12.025 | +13.432% | yes |
| second | Edge 256 | short | 110203 | direct256 | 256 | flex8 | 10.601 | 12.177 | +14.871% | yes |
| second | Edge 256 | short | 110207 | direct256 | 256 | fixedaxes | 10.926 | 12.044 | +10.236% | yes |
| second | Edge 256 | long | 110208 | calrepeat | 256 | fixedrepeat | 11.236 | 12.570 | +11.867% | yes |
| second | Balanced | long | 110207 | directrepeat | 512 | flexrepeat | 8.878 | 9.881 | +11.299% | yes |
| second | Balanced | long | 110205 | directrepeat | 512 | flexrepeat | 7.636 | 8.457 | +10.752% | yes |

## Boundary batches

Q and L count wall scores at most five and 15. Each entry averages eight fit medians. The last two columns count adaptive pairs inside the ceiling on original and repeat.

| Session | Batch | Pass | Q | L | Changed | Flex8 | FixedAxes | Direct | Switch | Paid | Repeat | Inside | Rep |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | Q127-511 | short | 127 | 639 | 0 | 8.711 | 8.301 | 8.693 | 8.813 | 8.853 | 8.785 | 3 | 4 |
| first | Q127-511 | long | 127 | 639 | 0 | 7.596 | 7.654 | 7.495 | 7.538 | 7.545 | 7.710 | 7 | 7 |
| first | Q127-512a | short | 127 | 640 | 8 | 9.258 | 8.590 | 9.335 | 8.826 | 9.061 | 8.930 | 7 | 5 |
| first | Q127-512a | long | 127 | 640 | 8 | 8.774 | 9.029 | 8.351 | 8.530 | 8.480 | 8.344 | 8 | 8 |
| first | Q127-512b | short | 127 | 640 | 8 | 8.088 | 8.062 | 8.165 | 8.029 | 7.620 | 7.874 | 8 | 8 |
| first | Q127-512b | long | 127 | 640 | 8 | 7.683 | 7.756 | 7.586 | 7.714 | 7.499 | 7.584 | 8 | 8 |
| first | Q127-513 | short | 127 | 641 | 8 | 9.149 | 8.934 | 9.492 | 9.126 | 9.253 | 8.987 | 6 | 7 |
| first | Q127-513 | long | 127 | 641 | 8 | 7.804 | 7.832 | 7.722 | 7.717 | 7.492 | 7.755 | 8 | 7 |
| first | Q128-511 | short | 128 | 639 | 0 | 8.293 | 8.489 | 8.658 | 8.310 | 8.497 | 8.441 | 7 | 6 |
| first | Q128-511 | long | 128 | 639 | 0 | 7.820 | 7.992 | 8.024 | 7.870 | 8.060 | 8.195 | 5 | 7 |
| first | Q128-512a | short | 128 | 640 | 3 | 7.891 | 7.896 | 7.926 | 8.038 | 7.915 | 7.885 | 6 | 8 |
| first | Q128-512a | long | 128 | 640 | 2 | 8.111 | 8.246 | 7.888 | 8.153 | 8.162 | 8.151 | 7 | 7 |
| first | Q128-512b | short | 128 | 640 | 3 | 8.700 | 8.848 | 8.769 | 8.752 | 8.675 | 9.045 | 7 | 5 |
| first | Q128-512b | long | 128 | 640 | 2 | 8.718 | 8.944 | 8.730 | 8.648 | 8.884 | 9.087 | 7 | 4 |
| first | Q128-513 | short | 128 | 641 | 3 | 7.740 | 7.672 | 7.327 | 7.822 | 7.498 | 7.498 | 8 | 8 |
| first | Q128-513 | long | 128 | 641 | 2 | 7.699 | 7.953 | 7.798 | 7.914 | 7.781 | 7.829 | 8 | 7 |
| second | Q127-511 | short | 127 | 639 | 0 | 6.876 | 7.387 | 6.896 | 6.811 | 6.819 | 6.906 | 8 | 8 |
| second | Q127-511 | long | 127 | 639 | 0 | 6.911 | 7.361 | 6.856 | 6.901 | 6.990 | 6.968 | 8 | 8 |
| second | Q127-512a | short | 127 | 640 | 8 | 7.018 | 7.500 | 7.036 | 7.451 | 6.690 | 6.732 | 8 | 8 |
| second | Q127-512a | long | 127 | 640 | 8 | 7.145 | 7.473 | 7.097 | 7.465 | 6.761 | 6.869 | 8 | 8 |
| second | Q127-512b | short | 127 | 640 | 8 | 7.124 | 7.636 | 6.893 | 7.593 | 6.704 | 6.671 | 8 | 8 |
| second | Q127-512b | long | 127 | 640 | 8 | 7.142 | 7.439 | 6.968 | 7.398 | 6.858 | 6.798 | 8 | 8 |
| second | Q127-513 | short | 127 | 641 | 8 | 7.245 | 7.505 | 7.210 | 7.523 | 7.043 | 7.223 | 7 | 7 |
| second | Q127-513 | long | 127 | 641 | 8 | 6.949 | 7.439 | 6.971 | 7.359 | 6.757 | 6.722 | 8 | 8 |
| second | Q128-511 | short | 128 | 639 | 0 | 6.852 | 7.834 | 6.906 | 6.884 | 6.727 | 6.826 | 8 | 8 |
| second | Q128-511 | long | 128 | 639 | 0 | 6.562 | 7.717 | 6.523 | 6.539 | 6.563 | 6.633 | 8 | 8 |
| second | Q128-512a | short | 128 | 640 | 0 | 6.764 | 7.584 | 6.779 | 7.522 | 6.732 | 6.802 | 8 | 7 |
| second | Q128-512a | long | 128 | 640 | 0 | 6.827 | 7.397 | 6.870 | 7.427 | 6.786 | 6.781 | 8 | 8 |
| second | Q128-512b | short | 128 | 640 | 0 | 6.703 | 7.419 | 6.717 | 7.420 | 6.678 | 6.657 | 8 | 8 |
| second | Q128-512b | long | 128 | 640 | 0 | 6.573 | 7.345 | 6.570 | 7.310 | 6.670 | 6.636 | 8 | 8 |
| second | Q128-513 | short | 128 | 641 | 0 | 6.932 | 7.614 | 6.760 | 7.570 | 6.866 | 6.800 | 8 | 8 |
| second | Q128-513 | long | 128 | 641 | 0 | 6.696 | 7.492 | 6.685 | 7.501 | 6.748 | 6.719 | 8 | 8 |

### Boundary misses

Same means the ordered CPU and GPU assignments match the faster control for that measurement. All times are milliseconds.

| Session | Batch | Pass | Fit | Policy | GPU | Best | Best ms | Time | Excess | Same |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | Q127-511 | short | 110206 | calibrated | 64 | fixedaxes | 8.361 | 9.209 | +10.144% | no |
| first | Q127-511 | short | 110206 | switch640 | 64 | fixedaxes | 8.361 | 9.268 | +10.848% | no |
| first | Q127-511 | short | 110206 | calrepeat | 64 | fixedrepeat | 7.906 | 8.924 | +12.878% | no |
| first | Q127-511 | short | 110206 | directrepeat | 64 | fixedrepeat | 7.906 | 8.832 | +11.716% | no |
| first | Q127-511 | short | 110206 | switchrepeat | 64 | fixedrepeat | 7.906 | 9.147 | +15.700% | no |
| first | Q127-511 | short | 110208 | calibrated | 64 | fixedaxes | 9.017 | 10.052 | +11.471% | no |
| first | Q127-511 | short | 110208 | direct256 | 64 | fixedaxes | 9.017 | 10.745 | +19.166% | no |
| first | Q127-511 | short | 110208 | switch640 | 64 | fixedaxes | 9.017 | 10.113 | +12.151% | no |
| first | Q127-511 | short | 110208 | calrepeat | 64 | fixedrepeat | 9.143 | 10.130 | +10.796% | no |
| first | Q127-511 | short | 110208 | switchrepeat | 64 | fixedrepeat | 9.143 | 10.439 | +14.180% | no |
| first | Q127-511 | short | 110201 | calibrated | 64 | flex8 | 10.394 | 11.882 | +14.317% | yes |
| first | Q127-511 | short | 110201 | switch640 | 64 | flex8 | 10.394 | 12.211 | +17.478% | yes |
| first | Q127-511 | short | 110201 | calrepeat | 64 | fixedrepeat | 8.830 | 11.471 | +29.906% | no |
| first | Q127-511 | short | 110201 | directrepeat | 64 | fixedrepeat | 8.830 | 12.179 | +37.926% | no |
| first | Q127-511 | short | 110202 | calibrated | 64 | fixedaxes | 7.918 | 8.750 | +10.512% | no |
| first | Q127-511 | short | 110202 | calrepeat | 64 | fixedrepeat | 8.393 | 9.280 | +10.561% | no |
| first | Q127-511 | short | 110203 | calibrated | 64 | fixedaxes | 7.556 | 9.172 | +21.384% | no |
| first | Q127-511 | short | 110203 | direct256 | 64 | fixedaxes | 7.556 | 8.721 | +15.421% | no |
| first | Q127-511 | short | 110203 | switch640 | 64 | fixedaxes | 7.556 | 8.437 | +11.664% | no |
| first | Q127-511 | short | 110203 | switchrepeat | 64 | fixedrepeat | 7.822 | 8.915 | +13.979% | no |
| first | Q127-511 | long | 110207 | calibrated | 64 | fixedaxes | 7.627 | 8.602 | +12.791% | no |
| first | Q127-511 | long | 110207 | direct256 | 64 | fixedaxes | 7.627 | 8.838 | +15.880% | no |
| first | Q127-511 | long | 110207 | switch640 | 64 | fixedaxes | 7.627 | 8.547 | +12.065% | no |
| first | Q127-511 | long | 110207 | calrepeat | 64 | fixedrepeat | 7.495 | 8.802 | +17.429% | no |
| first | Q127-511 | long | 110207 | directrepeat | 64 | fixedrepeat | 7.495 | 8.586 | +14.550% | no |
| first | Q127-511 | long | 110207 | switchrepeat | 64 | fixedrepeat | 7.495 | 8.273 | +10.373% | no |
| first | Q127-512a | short | 110204 | calibrated | 128 | fixedaxes | 8.223 | 10.214 | +24.214% | no |
| first | Q127-512a | short | 110204 | direct256 | 64 | fixedaxes | 8.223 | 9.422 | +14.578% | no |
| first | Q127-512a | short | 110204 | calrepeat | 128 | fixedrepeat | 8.650 | 9.771 | +12.959% | no |
| first | Q127-512a | short | 110204 | directrepeat | 64 | fixedrepeat | 8.650 | 9.576 | +10.696% | no |
| first | Q127-512a | short | 110207 | direct256 | 64 | fixedaxes | 9.436 | 10.964 | +16.188% | no |
| first | Q127-512a | short | 110207 | calrepeat | 256 | fixedrepeat | 8.813 | 9.947 | +12.870% | yes |
| first | Q127-512a | short | 110207 | directrepeat | 64 | fixedrepeat | 8.813 | 10.552 | +19.735% | no |
| first | Q127-512a | short | 110207 | switchrepeat | 256 | fixedrepeat | 8.813 | 10.014 | +13.632% | yes |
| first | Q127-512a | short | 110201 | direct256 | 64 | fixedaxes | 8.434 | 9.949 | +17.972% | no |
| first | Q127-512a | short | 110202 | direct256 | 64 | fixedaxes | 8.760 | 10.776 | +23.013% | no |
| first | Q127-512a | short | 110202 | switch640 | 256 | fixedaxes | 8.760 | 9.666 | +10.342% | yes |
| first | Q127-512a | short | 110203 | calrepeat | 128 | fixedrepeat | 7.415 | 8.173 | +10.225% | no |
| first | Q127-512a | long | 110205 | switch640 | 256 | flex8 | 6.729 | 7.577 | +12.595% | no |
| first | Q127-512a | long | 110205 | switchrepeat | 256 | flexrepeat | 6.640 | 7.709 | +16.095% | no |
| first | Q127-512a | long | 110206 | directrepeat | 64 | fixedrepeat | 7.519 | 8.383 | +11.495% | no |
| first | Q127-512a | long | 110208 | switch640 | 256 | flex8 | 6.936 | 7.893 | +13.787% | no |
| first | Q127-512a | long | 110208 | directrepeat | 64 | flexrepeat | 6.920 | 7.656 | +10.638% | yes |
| first | Q127-512a | long | 110208 | switchrepeat | 256 | flexrepeat | 6.920 | 7.768 | +12.254% | no |
| first | Q127-512b | short | 110206 | direct256 | 64 | fixedaxes | 9.546 | 11.027 | +15.511% | no |
| first | Q127-512b | short | 110206 | directrepeat | 64 | fixedrepeat | 9.460 | 11.852 | +25.279% | no |
| first | Q127-512b | short | 110206 | switchrepeat | 256 | fixedrepeat | 9.460 | 10.759 | +13.725% | yes |
| first | Q127-512b | long | 110205 | switch640 | 256 | flex8 | 6.839 | 7.555 | +10.480% | no |
| first | Q127-512b | long | 110201 | directrepeat | 64 | fixedrepeat | 8.546 | 9.696 | +13.462% | no |
| first | Q127-512b | long | 110202 | switchrepeat | 256 | flexrepeat | 6.543 | 7.277 | +11.220% | no |
| first | Q127-513 | short | 110204 | switch640 | 256 | fixedaxes | 10.228 | 11.345 | +10.917% | yes |
| first | Q127-513 | short | 110204 | calrepeat | 128 | fixedrepeat | 10.426 | 11.641 | +11.652% | no |
| first | Q127-513 | short | 110204 | directrepeat | 64 | fixedrepeat | 10.426 | 12.707 | +21.879% | no |
| first | Q127-513 | short | 110208 | calibrated | 128 | fixedaxes | 13.001 | 14.970 | +15.146% | no |
| first | Q127-513 | short | 110208 | direct256 | 64 | fixedaxes | 13.001 | 15.712 | +20.853% | no |
| first | Q127-513 | short | 110208 | switch640 | 256 | fixedaxes | 13.001 | 15.257 | +17.356% | yes |
| first | Q127-513 | short | 110208 | directrepeat | 64 | fixedrepeat | 13.622 | 14.985 | +10.005% | no |
| first | Q127-513 | short | 110201 | calibrated | 256 | fixedaxes | 7.571 | 8.434 | +11.396% | yes |
| first | Q127-513 | short | 110202 | direct256 | 64 | fixedaxes | 7.374 | 8.173 | +10.832% | no |
| first | Q127-513 | short | 110203 | directrepeat | 64 | fixedrepeat | 8.332 | 9.278 | +11.349% | no |
| first | Q127-513 | long | 110201 | calrepeat | 256 | fixedrepeat | 9.397 | 10.886 | +15.854% | yes |
| first | Q128-511 | short | 110205 | direct256 | 128 | fixedaxes | 8.933 | 10.824 | +21.172% | no |
| first | Q128-511 | short | 110205 | calrepeat | 128 | fixedrepeat | 8.657 | 9.604 | +10.933% | no |
| first | Q128-511 | short | 110207 | calibrated | 128 | fixedaxes | 9.299 | 10.857 | +16.754% | no |
| first | Q128-511 | short | 110207 | direct256 | 128 | fixedaxes | 9.299 | 11.447 | +23.097% | no |
| first | Q128-511 | short | 110207 | switch640 | 128 | fixedaxes | 9.299 | 10.787 | +16.007% | no |
| first | Q128-511 | short | 110207 | calrepeat | 128 | fixedrepeat | 9.637 | 11.300 | +17.254% | no |
| first | Q128-511 | short | 110207 | directrepeat | 128 | fixedrepeat | 9.637 | 11.272 | +16.958% | no |
| first | Q128-511 | long | 110204 | calibrated | 128 | fixedaxes | 8.476 | 9.645 | +13.793% | no |
| first | Q128-511 | long | 110204 | direct256 | 128 | fixedaxes | 8.476 | 9.846 | +16.160% | no |
| first | Q128-511 | long | 110204 | switch640 | 128 | fixedaxes | 8.476 | 9.764 | +15.196% | no |
| first | Q128-511 | long | 110204 | directrepeat | 128 | fixedrepeat | 8.896 | 10.196 | +14.616% | no |
| first | Q128-511 | long | 110206 | calibrated | 128 | fixedaxes | 8.208 | 9.040 | +10.131% | no |
| first | Q128-511 | long | 110208 | calibrated | 128 | fixedaxes | 9.293 | 10.917 | +17.473% | no |
| first | Q128-511 | long | 110208 | direct256 | 128 | fixedaxes | 9.293 | 10.662 | +14.728% | no |
| first | Q128-511 | long | 110208 | calrepeat | 128 | fixedrepeat | 9.631 | 11.625 | +20.702% | no |
| first | Q128-512a | short | 110207 | calibrated | 256 | flex8 | 6.621 | 7.286 | +10.045% | no |
| first | Q128-512a | short | 110203 | calibrated | 128 | fixedaxes | 8.260 | 9.422 | +14.070% | no |
| first | Q128-512a | short | 110203 | direct256 | 128 | fixedaxes | 8.260 | 10.775 | +30.440% | no |
| first | Q128-512a | short | 110203 | switch640 | 256 | fixedaxes | 8.260 | 10.648 | +28.902% | yes |
| first | Q128-512a | short | 110203 | directrepeat | 128 | fixedrepeat | 9.267 | 10.491 | +13.199% | no |
| first | Q128-512a | long | 110205 | switch640 | 256 | flex8 | 6.843 | 7.631 | +11.520% | no |
| first | Q128-512a | long | 110205 | switchrepeat | 256 | flexrepeat | 6.916 | 7.633 | +10.358% | no |
| first | Q128-512a | long | 110206 | switch640 | 256 | flex8 | 6.935 | 7.925 | +14.276% | no |
| first | Q128-512a | long | 110207 | calibrated | 128 | fixedaxes | 11.676 | 13.374 | +14.548% | no |
| first | Q128-512a | long | 110207 | calrepeat | 128 | fixedrepeat | 11.790 | 13.312 | +12.910% | no |
| first | Q128-512b | short | 110206 | switchrepeat | 256 | flexrepeat | 7.401 | 8.299 | +12.124% | no |
| first | Q128-512b | short | 110207 | calrepeat | 256 | fixedrepeat | 7.861 | 8.685 | +10.481% | yes |
| first | Q128-512b | short | 110208 | calrepeat | 128 | flexrepeat | 10.967 | 13.197 | +20.327% | yes |
| first | Q128-512b | short | 110208 | directrepeat | 128 | flexrepeat | 10.967 | 12.136 | +10.655% | yes |
| first | Q128-512b | short | 110201 | calibrated | 256 | flex8 | 7.052 | 7.939 | +12.575% | no |
| first | Q128-512b | short | 110201 | direct256 | 128 | flex8 | 7.052 | 8.180 | +15.999% | yes |
| first | Q128-512b | short | 110201 | switch640 | 256 | flex8 | 7.052 | 8.100 | +14.855% | no |
| first | Q128-512b | short | 110202 | calrepeat | 256 | fixedrepeat | 8.991 | 9.913 | +10.256% | yes |
| first | Q128-512b | long | 110204 | direct256 | 128 | flex8 | 14.793 | 16.726 | +13.069% | yes |
| first | Q128-512b | long | 110204 | calrepeat | 256 | flexrepeat | 15.809 | 17.613 | +11.414% | no |
| first | Q128-512b | long | 110204 | switchrepeat | 256 | flexrepeat | 15.809 | 17.551 | +11.019% | no |
| first | Q128-512b | long | 110205 | switchrepeat | 256 | flexrepeat | 7.731 | 8.669 | +12.135% | no |
| first | Q128-512b | long | 110206 | calibrated | 128 | fixedaxes | 7.873 | 8.895 | +12.987% | no |
| first | Q128-512b | long | 110206 | direct256 | 128 | fixedaxes | 7.873 | 8.818 | +12.001% | no |
| first | Q128-512b | long | 110206 | calrepeat | 128 | fixedrepeat | 7.963 | 8.913 | +11.928% | no |
| first | Q128-512b | long | 110208 | calrepeat | 128 | fixedrepeat | 8.023 | 8.830 | +10.056% | no |
| first | Q128-512b | long | 110201 | calrepeat | 256 | flexrepeat | 7.671 | 8.444 | +10.076% | no |
| first | Q128-512b | long | 110203 | switch640 | 256 | flex8 | 6.632 | 7.550 | +13.842% | no |
| first | Q128-512b | long | 110203 | switchrepeat | 256 | flexrepeat | 6.669 | 7.527 | +12.866% | no |
| first | Q128-513 | short | 110204 | switchrepeat | 256 | flexrepeat | 6.842 | 7.611 | +11.242% | no |
| first | Q128-513 | short | 110206 | switchrepeat | 256 | flexrepeat | 7.126 | 7.846 | +10.110% | no |
| first | Q128-513 | short | 110203 | switch640 | 256 | fixedaxes | 7.804 | 8.879 | +13.785% | yes |
| first | Q128-513 | short | 110203 | directrepeat | 128 | fixedrepeat | 8.016 | 9.465 | +18.075% | no |
| first | Q128-513 | long | 110205 | switch640 | 256 | flex8 | 6.330 | 7.532 | +18.975% | no |
| first | Q128-513 | long | 110205 | switchrepeat | 256 | flexrepeat | 6.351 | 7.554 | +18.947% | no |
| first | Q128-513 | long | 110207 | switch640 | 256 | flex8 | 6.950 | 7.787 | +12.049% | no |
| first | Q128-513 | long | 110208 | calrepeat | 128 | fixedrepeat | 8.481 | 9.345 | +10.183% | no |
| second | Q127-512a | short | 110203 | switchrepeat | 256 | flexrepeat | 6.513 | 7.296 | +12.020% | no |
| second | Q127-512a | short | 110202 | switchrepeat | 256 | flexrepeat | 6.587 | 7.250 | +10.075% | no |
| second | Q127-512a | short | 110208 | switchrepeat | 256 | flexrepeat | 6.780 | 7.476 | +10.264% | no |
| second | Q127-512a | short | 110206 | switch640 | 256 | flex8 | 6.385 | 7.290 | +14.188% | no |
| second | Q127-512a | short | 110206 | switchrepeat | 256 | flexrepeat | 6.372 | 7.227 | +13.428% | no |
| second | Q127-512a | long | 110201 | switchrepeat | 256 | flexrepeat | 6.733 | 7.537 | +11.935% | no |
| second | Q127-512b | short | 110203 | switch640 | 256 | flex8 | 6.668 | 7.338 | +10.045% | no |
| second | Q127-512b | short | 110202 | switch640 | 256 | flex8 | 6.665 | 7.801 | +17.040% | no |
| second | Q127-512b | short | 110202 | switchrepeat | 256 | flexrepeat | 6.486 | 7.224 | +11.372% | no |
| second | Q127-512b | long | 110203 | switchrepeat | 256 | flexrepeat | 6.600 | 7.333 | +11.112% | no |
| second | Q127-513 | short | 110201 | switchrepeat | 256 | flexrepeat | 6.962 | 7.901 | +13.477% | no |
| second | Q127-513 | short | 110208 | switchrepeat | 256 | flexrepeat | 6.891 | 7.641 | +10.894% | no |
| second | Q127-513 | short | 110207 | switchrepeat | 256 | flexrepeat | 6.330 | 7.150 | +12.963% | no |
| second | Q127-513 | short | 110205 | calibrated | 128 | fixedaxes | 7.869 | 9.413 | +19.616% | no |
| second | Q127-513 | short | 110205 | direct256 | 64 | fixedaxes | 7.869 | 9.260 | +17.671% | no |
| second | Q127-513 | short | 110205 | calrepeat | 128 | fixedrepeat | 8.195 | 10.394 | +26.838% | no |
| second | Q127-513 | short | 110205 | directrepeat | 64 | fixedrepeat | 8.195 | 10.301 | +25.704% | no |
| second | Q127-513 | long | 110208 | switch640 | 256 | flex8 | 6.812 | 7.703 | +13.082% | no |
| second | Q127-513 | long | 110208 | switchrepeat | 256 | flexrepeat | 6.787 | 7.554 | +11.301% | no |
| second | Q127-513 | long | 110207 | switch640 | 256 | flex8 | 6.317 | 7.228 | +14.420% | no |
| second | Q127-513 | long | 110207 | switchrepeat | 256 | flexrepeat | 6.309 | 7.087 | +12.318% | no |
| second | Q127-513 | long | 110206 | switchrepeat | 256 | flexrepeat | 6.764 | 8.055 | +19.094% | no |
| second | Q128-512a | short | 110203 | switch640 | 256 | flex8 | 6.278 | 7.217 | +14.950% | no |
| second | Q128-512a | short | 110203 | switchrepeat | 256 | flexrepeat | 6.286 | 7.242 | +15.219% | no |
| second | Q128-512a | short | 110202 | switch640 | 256 | flex8 | 6.231 | 7.196 | +15.501% | no |
| second | Q128-512a | short | 110202 | switchrepeat | 256 | flexrepeat | 6.386 | 7.082 | +10.903% | no |
| second | Q128-512a | short | 110201 | switchrepeat | 256 | flexrepeat | 6.417 | 7.199 | +12.193% | no |
| second | Q128-512a | short | 110208 | switch640 | 256 | flex8 | 6.556 | 7.482 | +14.125% | no |
| second | Q128-512a | short | 110208 | switchrepeat | 256 | flexrepeat | 6.496 | 7.651 | +17.790% | no |
| second | Q128-512a | short | 110207 | switch640 | 256 | flex8 | 6.221 | 7.125 | +14.522% | no |
| second | Q128-512a | short | 110207 | switchrepeat | 256 | flexrepeat | 6.130 | 7.267 | +18.543% | no |
| second | Q128-512a | short | 110206 | switch640 | 256 | flex8 | 6.890 | 8.413 | +22.098% | no |
| second | Q128-512a | short | 110206 | switchrepeat | 256 | flexrepeat | 6.767 | 8.200 | +21.166% | no |
| second | Q128-512a | short | 110205 | switch640 | 256 | flex8 | 6.478 | 7.525 | +16.168% | no |
| second | Q128-512a | short | 110205 | switchrepeat | 256 | flexrepeat | 6.503 | 7.567 | +16.358% | no |
| second | Q128-512a | short | 110204 | calrepeat | 128 | fixedrepeat | 7.900 | 9.088 | +15.031% | no |
| second | Q128-512a | short | 110204 | directrepeat | 128 | fixedrepeat | 7.900 | 8.998 | +13.900% | no |
| second | Q128-512a | long | 110203 | switch640 | 256 | flex8 | 6.265 | 7.270 | +16.032% | no |
| second | Q128-512a | long | 110203 | switchrepeat | 256 | flexrepeat | 6.265 | 7.028 | +12.185% | no |
| second | Q128-512a | long | 110202 | switch640 | 256 | flex8 | 6.445 | 7.164 | +11.148% | no |
| second | Q128-512a | long | 110202 | switchrepeat | 256 | flexrepeat | 6.371 | 7.224 | +13.386% | no |
| second | Q128-512a | long | 110208 | switch640 | 256 | flex8 | 6.869 | 7.656 | +11.459% | no |
| second | Q128-512a | long | 110207 | switch640 | 256 | flex8 | 6.238 | 7.205 | +15.507% | no |
| second | Q128-512a | long | 110207 | switchrepeat | 256 | flexrepeat | 6.187 | 7.256 | +17.282% | no |
| second | Q128-512a | long | 110205 | switch640 | 256 | flex8 | 6.782 | 7.496 | +10.536% | no |
| second | Q128-512a | long | 110205 | switchrepeat | 256 | flexrepeat | 6.801 | 7.617 | +11.999% | no |
| second | Q128-512b | short | 110203 | switch640 | 256 | flex8 | 6.420 | 7.276 | +13.318% | no |
| second | Q128-512b | short | 110203 | switchrepeat | 256 | flexrepeat | 6.398 | 7.326 | +14.507% | no |
| second | Q128-512b | short | 110202 | switch640 | 256 | flex8 | 6.252 | 7.183 | +14.899% | no |
| second | Q128-512b | short | 110202 | switchrepeat | 256 | flexrepeat | 6.246 | 7.156 | +14.581% | no |
| second | Q128-512b | short | 110208 | switch640 | 256 | flex8 | 6.616 | 7.486 | +13.145% | no |
| second | Q128-512b | short | 110208 | switchrepeat | 256 | flexrepeat | 6.530 | 7.568 | +15.900% | no |
| second | Q128-512b | short | 110207 | switch640 | 256 | flex8 | 6.123 | 7.080 | +15.637% | no |
| second | Q128-512b | short | 110207 | switchrepeat | 256 | flexrepeat | 6.095 | 7.199 | +18.099% | no |
| second | Q128-512b | short | 110206 | switch640 | 256 | flex8 | 6.917 | 7.636 | +10.393% | no |
| second | Q128-512b | short | 110206 | switchrepeat | 256 | flexrepeat | 6.798 | 7.686 | +13.072% | no |
| second | Q128-512b | short | 110205 | switch640 | 256 | flex8 | 7.034 | 7.860 | +11.755% | no |
| second | Q128-512b | short | 110205 | directrepeat | 128 | flexrepeat | 6.578 | 7.425 | +12.869% | yes |
| second | Q128-512b | short | 110205 | switchrepeat | 256 | flexrepeat | 6.578 | 7.694 | +16.954% | no |
| second | Q128-512b | long | 110203 | switchrepeat | 256 | flexrepeat | 6.422 | 7.284 | +13.415% | no |
| second | Q128-512b | long | 110202 | switch640 | 256 | flex8 | 6.241 | 6.996 | +12.093% | no |
| second | Q128-512b | long | 110202 | switchrepeat | 256 | flexrepeat | 6.209 | 7.063 | +13.753% | no |
| second | Q128-512b | long | 110201 | switch640 | 256 | flex8 | 6.493 | 7.366 | +13.448% | no |
| second | Q128-512b | long | 110201 | switchrepeat | 256 | flexrepeat | 6.404 | 7.192 | +12.304% | no |
| second | Q128-512b | long | 110207 | switchrepeat | 256 | flexrepeat | 6.336 | 7.216 | +13.894% | no |
| second | Q128-512b | long | 110206 | switch640 | 256 | flex8 | 6.413 | 7.316 | +14.071% | no |
| second | Q128-512b | long | 110206 | switchrepeat | 256 | flexrepeat | 6.269 | 7.384 | +17.794% | no |
| second | Q128-512b | long | 110205 | switch640 | 256 | flex8 | 6.476 | 7.361 | +13.663% | no |
| second | Q128-512b | long | 110205 | switchrepeat | 256 | flexrepeat | 6.510 | 7.505 | +15.298% | no |
| second | Q128-512b | long | 110204 | switch640 | 256 | flex8 | 6.824 | 7.697 | +12.778% | no |
| second | Q128-512b | long | 110204 | switchrepeat | 256 | flexrepeat | 6.879 | 7.638 | +11.025% | no |
| second | Q128-513 | short | 110203 | switch640 | 256 | flex8 | 6.350 | 7.356 | +15.840% | no |
| second | Q128-513 | short | 110203 | switchrepeat | 256 | flexrepeat | 6.354 | 7.383 | +16.196% | no |
| second | Q128-513 | short | 110202 | switch640 | 256 | flex8 | 6.506 | 7.625 | +17.197% | no |
| second | Q128-513 | short | 110202 | switchrepeat | 256 | flexrepeat | 6.413 | 7.866 | +22.658% | no |
| second | Q128-513 | short | 110201 | switch640 | 256 | flex8 | 6.387 | 7.446 | +16.577% | no |
| second | Q128-513 | short | 110201 | switchrepeat | 256 | flexrepeat | 6.436 | 7.435 | +15.527% | no |
| second | Q128-513 | short | 110208 | switch640 | 256 | flex8 | 6.523 | 7.701 | +18.059% | no |
| second | Q128-513 | short | 110208 | switchrepeat | 256 | flexrepeat | 6.513 | 7.661 | +17.635% | no |
| second | Q128-513 | short | 110207 | switchrepeat | 256 | flexrepeat | 6.343 | 7.124 | +12.316% | no |
| second | Q128-513 | short | 110205 | switch640 | 256 | flex8 | 6.689 | 7.367 | +10.140% | no |
| second | Q128-513 | short | 110205 | switchrepeat | 256 | flexrepeat | 6.594 | 7.653 | +16.071% | no |
| second | Q128-513 | long | 110202 | switchrepeat | 256 | flexrepeat | 6.395 | 7.198 | +12.565% | no |
| second | Q128-513 | long | 110201 | switch640 | 256 | flex8 | 6.432 | 7.232 | +12.434% | no |
| second | Q128-513 | long | 110201 | switchrepeat | 256 | flexrepeat | 6.404 | 7.301 | +14.007% | no |
| second | Q128-513 | long | 110208 | switch640 | 256 | flex8 | 6.528 | 7.721 | +18.275% | no |
| second | Q128-513 | long | 110208 | switchrepeat | 256 | flexrepeat | 6.593 | 7.695 | +16.703% | no |
| second | Q128-513 | long | 110207 | switch640 | 256 | flex8 | 6.213 | 7.305 | +17.569% | no |
| second | Q128-513 | long | 110207 | switchrepeat | 256 | flexrepeat | 6.193 | 7.592 | +22.586% | no |
| second | Q128-513 | long | 110206 | switch640 | 256 | flex8 | 6.376 | 7.519 | +17.921% | no |
| second | Q128-513 | long | 110206 | switchrepeat | 256 | flexrepeat | 6.434 | 7.543 | +17.235% | no |
| second | Q128-513 | long | 110205 | switch640 | 256 | flex8 | 6.450 | 7.524 | +16.650% | no |
| second | Q128-513 | long | 110205 | switchrepeat | 256 | flexrepeat | 6.438 | 7.510 | +16.660% | no |
| second | Q128-513 | long | 110204 | switch640 | 256 | flex8 | 6.888 | 7.678 | +11.469% | no |
| second | Q128-513 | long | 110204 | switchrepeat | 256 | flexrepeat | 6.859 | 7.633 | +11.292% | no |
