# D1.8 follow-up · Can gradients learn a symbol code and a route?

The original five arms and their negative results remain frozen at `ddde350`. The earlier unrestricted neural CA failed the length test, and the hard straight-through tables stayed blank. A nonzero-gradient test on a known working program does not establish that gradients reach the tables at the actual initialization. Check that distinction before drawing a conclusion about the optimizer.

## Scope before development

Test a structured neural alternative in which a first-arrival wave writes a learned latent symbol and a learned local policy moves a mark using adjacent symbols and compass inputs. The architecture may supply propagation, write-once memory, the number of symbols, and a single-move decision. Disclose any further structure. Use only final path masks on short 11×11 inputs. No known program, distances, teacher trajectories, scored discrete proposals or selection by transfer accuracy in training. Development may use separate short splits. Freeze the architecture, hyperparameters, seeds and tests before the reported fits. Publish every selected checkpoint before generating fresh test panels.

Use eight new fits, without restarts or selection across seeds. A strong follow-up result requires every fit to solve 4,000/4,000 training masks and exceed 90% exact masks separately on each of DFS, Prim and tied 101×101 mazes. Also require over 90% exact on routes longer than 8 and longer than 16 on each of six fresh 21×21 and 31×31 panels. This tests both cutoffs appearing in the original plan and protocol. A test on a reused panel alone cannot meet the decision. Report both the relaxed model and any hard decoding separately, and check what breaks when the state or direction preference is removed.

A successful structured model would narrow the gap between gradient learning and local search. It would not reverse a failed original arm or establish generalization for an unrestricted cellular automaton.
