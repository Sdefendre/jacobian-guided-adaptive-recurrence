# Exploratory check for the next live run

This question arose after session one, while the second process was building inputs and before inspecting its measurements. The [registered](protocol.md) policies and tests remain fixed. The original and repeated controls use ordered CPU queues for the first time in D3.1.

Revisit the [D3.0 proposal](../d30/prediction.md) to switch when Q < 256 and L ≥ **768**. The ordered Fixed256 control won 7/8 on S704 and 24/24 on S768, S800 and S831 together in the first recording. It won only 3/8 on S512. Does the lower threshold improve on L ≥ 1,024 with matched ordering in session two?

Price each choice with its independently timed repeat, against the faster of the original controls. Report agreement, changed decisions and improvements among them, savings against both originals, fraction within 10%, mean and worst overhead. Score transfer separately. The first session motivated the question and serves only to describe it. No quota is changed live, the selection cost of a new policy is unknown and the repeat estimates cannot pass the live test.
