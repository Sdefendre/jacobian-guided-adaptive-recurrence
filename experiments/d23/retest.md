# Timing sensitivity check

The [original run](results.json) passed both one-worker Overlap criteria on both primary sets. Overlap ×8 cleared the stronger threshold in 3/8 and 6/8 fits. Load was high and changing, and the later fits sometimes favored CPU ×8.

Repeat only the 512/128 interleaved requests from the original study. Use exactly the same fits, input order, devices and eight timed rounds per policy. Reverse the order of the 16 fit/set blocks, keeping the Latin square fixed within each block. Use new processes, freshly initialized pools and the original primary warmup. Verify against the original input hashes, output digests, ticks and device-specific work. Save all trials separately. Report the same decisions, elapsed times and system load. This is one additional timing sample on seen cases, with no controlled change to background jobs or machine configuration. It cannot change the original score or establish causality for system load.
