# D2.7 · Separate check of the no-room result

After the two [main sessions](protocol.md), we observed that Span8 sent only island mazes to Metal on both no-room batches. It beat Dense8 by at least 10% in all 16 of those pairs. The two batches had the same mixture. This follow-up tests that finding on unseen inputs. It cannot change the main decision.

Use one new process and the unchanged eight strategies, fits, schedule rotations, warmup, load, timing, correctness and failure rules from session one. Keep the large set balanced and common within the session. No small maze is a room. Use 0, 256, 512, 683, 1,024 and 1,536 islands out of 2,048. Split the rest evenly between slalom and forks, giving a spare case to slalom. The 683 condition independently repeats the original proportions. Start with 512, 0, 1024, 256, 1536, 683 and rotate one position per fit. Use the same generation, shuffle and draw conventions with base 129000 and slots in ascending island count. Exclude all 52,096 earlier layouts, then all earlier follow-up layouts. Record the follow-up in its own file.

- **Replication.** At 683 islands require Span8 to save 10% against Dense8 on all eight fits.
- **Transfer.** When at least 512 islands are available at a different proportion (512, 1,024 and 1,536), apply that test to all 24 pairs. Report how many selected GPU cases are islands. Compare against the faster CPU and the faster of Tail8 and Random8 too.
- **Stress.** Below 512 islands the GPU cannot receive only islands. Report both mixes and all failures. A loss against CPU or the simple splits matters even when Span8 beats Dense8.

All comparisons use median caller time, including selection, and the same exact threshold as before. This check was designed after seeing the main results. It varies the composition and difficulty together, so it cannot isolate a causal effect of family membership.
