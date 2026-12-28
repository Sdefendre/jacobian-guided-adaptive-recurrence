# D1.9 · Can a maze solver learn when its answer is ready?

D1.8's sampled models routed perfectly but waited for a complete wave, then stopped when the mask ceased changing. Remove both checks. Let the wave and token advance concurrently. Learn a per-tick halt decision on 11×11 mazes with 2–8 move answers. Keep the first-arrival architecture and hard routing. The controller gets local symbols, without endpoint flags, elapsed time, distances, solver actions or a comparison with the last mask. A safety cap counts as failure.

The primary study uses every frozen sampled model from D1.8, paired with eight fresh training splits. Supervise the controller with only the terminal path mask and a cost for time. Separately refit the original sampled route models from scratch on the new splits and then train their controllers. Keep failures. No model selection by transfer.

## What would count as progress

For **each** primary pair require 4,000/4,000 exact training masks and perfect exact masks at the earliest correct tick on **every** fresh test panel. Include 21×21, 31×31, 101×101 and a larger stress test. Require at least 20% fewer logical rounds pooled over the 101×101 panels versus the original D1.8 execution of the same weights. Check reused test cases separately. Compare a time-only learner, a fixed budget, a supplied local stopping rule and disabled halting. Distinguish the change of schedule from the contribution of the learned decision. Publish the protocol and code before fitting and freeze the models before generating new panels.

D1.7 already found a discrete stopping rule. We know its solution. This tests whether training a small controller can recover that behavior from short answers. It makes no claim about Jacobian-based halting or unrestricted cellular automata.
