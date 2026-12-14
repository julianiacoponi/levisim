# levisim in geometric algebra

```{image} ../ga/media/contact_sheet.jpg
:alt: Ten scenes of levisim in geometric algebra
:target: ../ga/index.html
```

`levisim.ga` restates ten pieces of levisim's physics with
[numga](https://github.com/EelcoHoogendoorn/numga), a geometric algebra library, and tests each
against the vector-calculus code in the rest of the package. It is optional:
`pip install "levisim[ga]"`.

<a href="../ga/index.html"><strong>Open the interactive page</strong></a>: ten live scenes, one at
a time from a menu (traps first, then the scenes from the author's papers, then the rest), in a day or a night theme, each with sliders, presets from the published
experiments that levisim reproduces, a short explanation and the lines of `levisim.ga` behind it.

| | Scene | Module of `levisim.ga` | Paper |
|---|---|---|---|
| 1 | Anatomy of a tweezer focus | `tweezer_focus` | |
| 2 | The dark focus | `dark_focus` | Almeida et al. (2023) |
| 3 | The Paul trap | `paul_trap` | Conangla et al. (2020) |
| 4 | Diamagnetic levitation | `diamagnetic` | Slezak et al. (2018) |
| 5 | Four traps, one grammar | | |
| 6 | Coherent scattering into a cavity | `coherent_scattering` | PRR 5, 013013 (2023) |
| 7 | A directional noise bath | `directional_noise` | PRR 6, 013129 (2024) |
| 8 | The bright mode of an array | `array_modes` | PRR 8, 033286 (2026) |
| 9 | Optical binding | `optical_binding` | Rieser et al. (2022), Reisenbauer et al. (2024) |
| 10 | Libration and rotation | `libration` | Hoang et al. (2016), Reimann et al. (2018), van der Laan et al. (2021) |

The idea in one paragraph: the electromagnetic field is one object, the bivector F = E + I·ZH, and
intensity, energy flow, the electric-magnetic balance, spin and torque are products of it. Noise
spectra and coupled modes are linear maps that split by grade: the spectral map of the directional
bath into an ellipse (the co-spectrum) and a bivector (the quad-spectrum), and the dynamical map of
an array into a diagonal part and the one dyad through which the light acts. The full account is
in [`levisim/ga/README.md`](https://github.com/julianiacoponi/levisim/blob/main/levisim/ga/README.md).

The page and the [web labs](../interactive_labs.md) point at each other. Each scene links to the lab
that simulates the same physics, and in every lab a timetable of "geometric algebra seminars" is
taped to the door of the laser controlled area: click it to read it, then pick a seminar to open
its scene in a new tab. The seminars that belong to the lab you are in are highlighted. Presets
marked UCL come from papers of the UCL optomechanics groups (Barker, Monteiro), from 2015 on.

The page's data is exported by `docs/guide/scripts/ga/export_scenes.py`, a film of each scene is
recorded by `docs/guide/scripts/ga/film_scenes.py` into `docs/ga/media/`, and `tests/test_ga.py`
checks every module against levisim. `docs/guide/scripts/ga/audit_plots.py` sweeps every slider and
reports any plotted line that leaves its axes.
