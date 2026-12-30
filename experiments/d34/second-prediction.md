# Secondary prediction for the reversed session

The second process is building inputs. I chose this prediction after examining the [first record](first.json), before reading any second-session results. It has no effect on the [registered tests](protocol.md), controls, inputs or timing order.

In the first additional sweep, moving directly to 256 at L ≥ 512 split six affected mixtures cleanly. Relative to Direct256 and DirectRepeat, LowJump lost all three batch means for L = 512, 544, 576 and won all three for L = 640, 704, 767. It also won both comparisons on the separate natural S512 batch (L = 640).

## Prediction

Among additional batches where LowJump differs from Direct256, split by L at **640**. In the second session, predict LowJump will be slower on average below that split and faster on average at or above it. Require those directions against **both** Direct256 and DirectRepeat in each band, plus a strict majority of batch means in the predicted direction against each. Empty bands fail. Separately predict it beats both on the natural S512 batch mean. Report all directions including exceptions.

The split suggests a possible rule that sends 256 for 0 < Q < 256 and L ≥ 640, using Direct256 elsewhere. No such hybrid is running here. The comparisons use three independently timed policies and the same eight fits per batch. They cannot establish the best cutoff or a full latency pass.
