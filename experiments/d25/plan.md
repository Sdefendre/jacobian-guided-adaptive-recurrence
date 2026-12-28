# D2.5 · Where does sharing a batch with Metal help?

[D2.4](../d24/README.md) found a consistent advantage after examining the results. With one CPU solver worker and 2,048 side-33 mazes alongside 128 side-65 mazes, sending the small batch to Metal beat the other four fixed schedules in every fit. The Mac was busy and the same eight models recurred throughout.

Freeze that comparison before generating new data. Test it in two separate sessions with fresh, disjoint layouts, no deliberate contention and a lower-load target. Vary the small batch count, keep the large batch fixed and measure the cost of executing the same split sequentially. Retain parallel CPU controls.

Also test whether sharing the small batch with eight CPU workers can beat the best existing parallel assignments. Use a predetermined split and the same frozen model across devices. Report each comparison independently. This is a study of execution time and correctness. A scheduling gain cannot establish a Jacobian advantage.
