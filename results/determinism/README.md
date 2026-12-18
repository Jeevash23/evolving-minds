# The same bytes from another build

| File | What it is |
| --- | --- |
| `golden.json` | The reference of the current simulation number, made with `em selfcheck --out results/determinism/golden.json` from the default build (`target-cpu=native`) on an x86_64 Linux machine. Each file a case writes is listed with its SHA-256 |
| `golden-sim-2.json` | The reference of sim-2, the oldest simulation number this build reproduces. 20 runs of 10 cases, 140 files. `em selfcheck --as sim-2 --against results/determinism/golden-sim-2.json` shows that the current build still writes these bytes for a config that asks for no newer option |
| `builds.txt` | Three other builds of the same source, each run through `em selfcheck` against the reference |

All three builds wrote every file the same as the reference: baseline x86-64 with no AVX and no FMA, optimisation level 1 with 16 codegen units, and the x86-64-v3 release build.

A new `golden.json` is needed when `ENGINE_VERSION` is raised, or when a case is added for an option that writes a new file, as the compact lineage did. Until then a build that fails this check has changed the simulation by mistake. `golden-sim-2.json` is never written again. A build that fails against it no longer reproduces runs made with sim-2.

`builds.txt` was made against the sim-2 reference, which is now `golden-sim-2.json`.
