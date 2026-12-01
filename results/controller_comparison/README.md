# Controller comparison

Four individual variants, followed by three combinations, each tested on the **same 20 saved starts**. The existing 20-run guided-recovery controller is included as the reference; its results and videos are reused unchanged.

All variants use Cartesian admittance. Only the selected compliance/recovery features differ. Geometry, weld, friction (0.3 static / 0.2 dynamic), 40 mm socket, 30 s timeout, 30 N insertion-phase abort, drive, final-approach limits, and starting errors match the reference. Success is first table contact. Bottom impact is excluded from reported peak force.

Mean solve time includes **successful trials only**. Recovery trials counts attempts that used any stall-recovery routine.

| Controller | Success | Mean solve, s | Max peak force, N | Force aborts | Timeouts | Recovery trials | Details |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Remote-center compliance | 10/20 | 26.51 | 42.45 | 10 | 0 | 0 | [Trials + videos](rcc/README.md) |
| Anisotropic damping | 20/20 | 26.11 | 25.28 | 0 | 0 | 0 | [Trials + videos](anisotropic/README.md) |
| Unload and retry | 14/20 | 28.20 | 34.23 | 3 | 3 | 0 | [Trials + videos](unload/README.md) |
| Dither recovery | 14/20 | 28.20 | 34.23 | 3 | 3 | 0 | [Trials + videos](dither/README.md) |
| Anisotropic damping + unload | 20/20 | 26.11 | 25.28 | 0 | 0 | 0 | [Trials + videos](anisotropic_unload/README.md) |
| Remote-center + anisotropic damping + unload | 15/20 | 26.11 | 56.68 | 5 | 0 | 0 | [Trials + videos](rcc_anisotropic_unload/README.md) |
| Anisotropic damping + unload + dither | 20/20 | 26.11 | 25.28 | 0 | 0 | 0 | [Trials + videos](anisotropic_unload_dither/README.md) |
| Anisotropic damping + unload + guided recovery | 20/20 | 26.11 | 25.28 | 0 | 0 | 0 | [Trials + videos](../full_insertion/README.md) |

[All trial metrics (CSV)](all_trials.csv) · [Summary data](summary.json)

**Interpretation:** No stall-recovery routine activated in these runs. The comparison therefore measures the base compliance behavior, with recovery features remaining inactive. Anisotropic damping alone matched the reference on all 20 starts.

## Controller variants

- **Remote-center compliance:** Virtual compliance center 20 mm beyond the peg tip, with uniform translational damping.
- **Anisotropic damping:** Lower sideways damping and lower tilt damping allow contact-driven alignment.
- **Unload and retry:** Uniform translational damping; stalled insertion unloads and resets the wrench equilibrium before retrying.
- **Dither recovery:** Uniform translational damping; stalled insertion adds 0.2 mm translational and 0.3 degree rotational oscillations at 1 Hz.
- **Anisotropic damping + unload:** Directional compliance with unloading and equilibrium reset on a stall.
- **Remote-center + anisotropic damping + unload:** Virtual remote-center compliance with directional damping and unloading on a stall.
- **Anisotropic damping + unload + dither:** Directional compliance with unloading followed by oscillatory recovery on a stall.
- **Anisotropic damping + unload + guided recovery:** Directional compliance with unloading and a contact-moment-guided sideways correction on a stall.

Reproduce in the Drake environment:

```bash
python evaluation/controller_comparison.py --workers 4
```

Completed reports are reused. Add `--output results/controller_comparison_replay` for a fresh run in a separate folder.
