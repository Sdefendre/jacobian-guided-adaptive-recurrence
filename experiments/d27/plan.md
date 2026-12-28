# D2.7 · Does picking the densest mazes help?

In [D2.6](../d26/README.md) the densest quarter was exactly the set of room mazes. All eight CPU workers could share the remaining work with Metal, but it was unclear whether counting open cells added value. A small exploratory check reused two sets of mazes.

Measure two new sessions with randomized input order and six fractions of room mazes from zero to 100%. Compare Dense8 head to head with a fixed slice and a reproducible uniform random assignment. Keep the GPU batch size, CPU queue, model and required outputs identical. Include CPU-only alternatives and a diagnostic that changes the order of the same GPU cases. Report the cost of assigning the work and judge success by complete request time.

Commit a detailed protocol and freeze the scorer before generating the test mazes. Publish all measurements, including misses. A speedup here would establish a scheduling result on this device. This experiment cannot establish a Jacobian advantage.
