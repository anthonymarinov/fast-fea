# Cyclic deterioration comparison

## Frozen evaluation protocol · 25 December 2026

This experiment asks whether a simple accumulated-rotation law improves the signed moment history over the [bilinear replay](SHAKE_TABLE.md#replaying-measured-steel-column-rotations) in a second experimental program. It is a retrospective comparison. The recordings are public. We inspected the headers and early calibration ranges before choosing the split.

**Development.** Use only the three previously scored Cravero, Elkady and Lignos (2020) specimens A3, B3 and C3 to estimate deterioration. Give each specimen equal weight in the mean squared relative L2 error of its later signed base moments. A piecewise linear multiplier on the undamaged response gave a smaller training error with cumulative absolute plastic rotation in radians than in multiples of the estimated yield rotation. The fitted onset was effectively zero, capacity 0.27137 rad and residual fraction 0.27624. Freeze the rounded values **0 rad, 0.27 rad and 0.28** for both development and transfer. No event-specific deterioration fitting.

**Transfer.** Include every base-end record in the [Elkady and Lignos (2018) directory at the pinned source revision](https://github.com/amaelkady/Steel-Columns-Test-Data/tree/1562c914b29b019bb0472eab7c1e6fb719a57a63/Elkady%20and%20Lignos%20%282018%29/Base%20end%20moment-chord%20rotation%20response). This gives C1, C2, C3 and C5 through C10. C4 is absent. The two programs have different specimens named C3. Keep their input folders separate.

For every record, preserve the existing first-sample offset correction. Estimate stiffness from the first excursion below 0.003 rad and yield moment from the absolute peak up to and including the first absolute 0.015 rad crossing. Keep the original 2% hardening. Replay the full rotation history through each law, carrying state over the split. Only score subsequent moments. Both laws see identical rotation inputs and specimen-specific early data. The comparison tests transfer of deterioration parameters conditional on these inputs.

**Primary outcome.** Report all nine later-history relative L2 errors, their median for each model, and the number improved. Also report peak and signed work errors, including the interval across the split. Treat regressions and changes of sign as evidence about applicability. Leave the bilinear spring as the default regardless of the result. This is a phenomenological column proxy with no explicit axial interaction, local buckling, biaxial response or fracture.
