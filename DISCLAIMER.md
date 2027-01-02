# Disclaimer regarding use of LLMs

_"While in early 2025 I dabbled with using ChatGPT and DeepSeek to give me starting points for certain more generic parts of this code (help with wrappers etc.) the only thing that remains of legitimate value that I gained from using those tools is the first attempt at the `docker-compose.yaml`, which I otherwise would have likely laboured a bit harder to do. Otherwise this code was proudly written without any LLM generated code :-)_"

The above is what I had written before my access to Opus and then Fable in late October 2026.
I think it's fair to say that at some point in 2026 (probably not until mid-late summer), these models became super-intelligent at coding and maths, and therefore most theoretical science (at least: they removed the main bottleneck of actually producing accurate work).

The last commit I made without Claude's help is https://github.com/julianiacoponi/levisim/commit/247fb55ee1f19ddab5675de858cb6490cbf2a249. Since then, everything added to the repository has been written with heavy use of LLMs, at my request and under my review. In broad strokes:

| When | Model | What it did |
|---|---|---|
| Early 2025 | ChatGPT, DeepSeek | Starting points for some generic code; only the first `docker-compose.yaml` survived. |
| October - November 2026 | Claude (Anthropic) | Bug fixes and packaging, so that `pip install levisim` works on a fresh machine. The two-tone entanglement study and its modules. The README, the documentation site, the tests and CI workflows, logging, the stochastic simulations section, the notebooks and paper reproductions, and the PyPI release work. |
| November - December 2026 | Gemini (Google DeepMind, in Antigravity) | The interactive Three.js web labs and their tests. The Fortran 2008 rewrite and its Python bindings. A polish of the notebooks, a reorganisation of the documentation, and the architecture diagram. |
| December 2026 - January 2027 | Claude (Anthropic) | The logo and favicon. The web labs' robot guides, lab room, missions and papers list. `levisim.ga`, the geometric-algebra subpackage built on numga, with its interactive page of eleven scenes and their films. Two audits of the whole codebase before 1.0.0 and the fixes that followed (#168-#177 and #208-#223). Radially and azimuthally polarised light, with its trap (`VectorialTweezer`). In the second one the physics was derived again, the implementations were compared with each other and with exact solutions, and errors were planted in the code to test the tests. After 1.0.0, one site with the docs of every version, and a switch between them. |

For anything more detailed (what each session changed, what it found, and what it could not fix) see the commit history, the pull requests and `CHANGELOG.md`.
