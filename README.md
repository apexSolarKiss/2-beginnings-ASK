# 2 beginnings

An interactive diptych by **asymptotic system key // Andrew S Klug**, 2026. Each colored cell shows where a small neural network landed after training. The left panel maps a broad field of starts. The right samples a square within it at finer spacing. Two adjacent starts there reached different destinations.

[Open the instrument](https://2-beginnings.a-s-k.studio/) · [Making + sources](https://2-beginnings.a-s-k.studio/making/) · [On ASK](https://a-s-k.studio/asymptotic-system-key#2-beginnings) · [Download the offline edition](https://github.com/apexSolarKiss/2-beginnings-ASK/releases/latest)

## Play and save

The plate opens in violet and muted lavender. Recolor chooses one of the three other pairings and changes both panels together. Undo steps back through the colors. Original colors restores the opening pair. Switch to Source view to locate the inset and the selected starts. Save PNG captures the current view, colors and frame.

## Open locally

For the offline edition, extract the ZIP and open `index.html` in a browser. The instrument, Making + sources, fonts and PNG export all run from disk.

In a source checkout, open `web/index.html`, or serve it locally with `python3 -m http.server 8000 --directory web` and visit `http://localhost:8000/`. Production serves the same `web/` directory as a static Vercel project with no build step.

## Computation

Andrew Ly and Pulin Gong developed the model, training implementation and source data. This study independently computed the two 342 × 342 fields and compared their classes to Figure 3a–b of the revised preprint. Agreement was 116,709 of 116,964 sampled positions in the parent and 116,476 of 116,964 in the inset. Exact figure reproduction remains open. The browser reads precomputed fields. The repository includes the two grids, comparison tables, selected starts, pinned sources and replay instructions. [Computation record](science/SCIENCE.md) · [Revised preprint](https://arxiv.org/abs/2510.05606v3) · [Pinned research software](https://github.com/anly2178/riddled_basins_neural_network/tree/88cac9bc35e5133b1c9e438f795e70d9d1262532)

## Credits and reuse

ASK directed the piece and selected its opening colors. Codex-74 computed the fields, composed and implemented the diptych, proposed its four-pair catalog and retained the cyan/plum rendition. The instrument uses controls and export routines from design-system-ASK, with Inter and JetBrains Mono.

ASK licenses its implementation, technical documentation and generated numerical results under Apache 2.0 to the extent it holds rights in them. The artistic composition, exported art plates and preview images are portfolio works of Andrew S Klug with rights reserved. Third-party software, source data and fonts carry their respective notices. [License](LICENSE) · [Component credits and terms](NOTICE)
