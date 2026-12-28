# D3.2 · Can GPU ordering make Step8 more reliable?

[D3.1](../d31/README.md#next-test) found a useful intermediate GPU quota and a separate benefit from breaking ties by wall orientation. Test both together on fresh data. Compare Step8 with and without Axes, use matched controls, preserve natural batches for the main result and test the Q = 127 and 128 boundary separately. Keep Half forks visible on transfer.

Freeze the rules and analysis before generating new inputs. Retain every measurement. The main standard remains lower mean caller time than both matched controls in each session with no comparison over 10% slower than the faster control. These are scheduling experiments using frozen models.
