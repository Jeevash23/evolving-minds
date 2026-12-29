# Contributing

Thank you for helping. This file says how to build and test the engine and which rules keep its results exact. The reasons behind the rules are in `docs/DESIGN.md`.

## Build

You need a stable Rust toolchain.

```sh
cargo build --release
```

This gives `target/release/em`, the command line, and `target/release/em-view`, the app. `.cargo/config.toml` builds for the processor you build on. That changes speed and never results.

The GPU backend needs a Vulkan-capable graphics card when it runs. Everything else runs on the processor.

## Test

```sh
cargo test --release
em selfcheck --against results/determinism/golden.json
em selfcheck --as sim-2 --against results/determinism/golden-sim-2.json
```

All three must pass before a change is merged. `cargo clippy --release --workspace --all-targets` must end without an error. Its warnings are advice.

| Check | What it shows |
| --- | --- |
| `cargo test --release` | The gates. Energy balances on every tick, a rerun gives identical bytes on any thread count, a resumed run matches one that was not stopped, foraging improves from random brains, every probe is calibrated, and every option keeps the same promises |
| `em selfcheck --against results/determinism/golden.json` | This build, on this machine, writes the same bytes as the reference for a fixed set of small runs |
| `em selfcheck --as sim-2 --against results/determinism/golden-sim-2.json` | A config that asks for no newer option still gives the bytes of the oldest simulation number this build reads, so old runs still reproduce |

Tests run in release mode on purpose. The workspace has one optimised profile, and several gates run whole small evolutions.

The Python package has its own tests. They make small runs with the `em` you built.

```sh
pip install -e python
python -m pytest python/tests
```

The app's screens have no automated tests. Check a change to the app by drawing the screen to a picture, for example `em-view --screen runs --screenshot out.png`.

## Changing the simulation

Any change that could alter a number a simulation produces must follow these rules. They are what lets an old run be reproduced by a new build.

1. **No platform maths in the engine.** Never call `sin`, `cos`, `ln`, `exp`, `tanh` or `powf` from the standard library in `crates/engine`. Use `crates/engine/src/detmath.rs`, which is built from the operations IEEE 754 fixes bit for bit.
2. **Randomness only from keys.** Derive a key with a purpose of its own (`crates/engine/src/key.rs`). Never use a generator with state, and never add the `rand` crate.
3. **Sums in a fixed order.** Loop in index order and do not hand a sum to threads.
4. **Every new option is off by default.** Leave it out of the frozen config at its default with `skip_serializing_if`, so every existing config keeps its hash. Compare the hashes of everything in `configs/` with `em config FILE --json` before and after.
5. **Raise the simulation number.** Bump `ENGINE_VERSION` and `SIM` in `crates/engine/src/config.rs`.
6. **Add a selfcheck case.** Add a small case that turns the new option on to the end of `CASES` in `crates/cli/src/selfcheck.rs`. Then write a new reference with `em selfcheck --out results/determinism/golden.json`.
7. **Never change the old references.** The first ten cases of `CASES` and `results/determinism/golden-sim-2.json` stay as they are. `em selfcheck --as sim-2` must pass before and after your change.
8. **Add a gate.** A test in `crates/engine/tests/gates.rs` that checks the energy books, a rerun and a resume with the option on.

Run the sim-2 check first, raise the number second and write the new reference last. `docs/DESIGN.md` has the same steps with the reasons, under "Adding an option safely".

A change that adds a command or touches only the app leaves the simulation number as it is. Both selfchecks must still pass against the references as they are.

## Adding a brain

A brain can be added without changing the engine. Register it under a name and call `em_cli::run()`. Every `em` command then works with it, the probes and recordings included, and the app opens the runs it writes. `docs/ADDING-A-BRAIN.md` walks through a complete example, `crates/cli/examples/own_brain.rs`, and the checks a new brain should pass.

A brain that should be built into `em` itself is added the same way, through the registry, as the `grow` and `grow-plastic` brains are.

## Code style

- **Explain why in the comments.** Every file starts with a `//!` comment that says what it is. Doc comments are plain sentences that say what a thing does and why, in British spelling.
- **Document every config field.** Say what it does, its default, and that it is left out of the frozen form at that default.
- **Name tests as sentences.** A test name says what holds, such as `energy_balances_on_every_tick`.
- **Errors say what to do.** A config error names the setting and what it needs, such as `predators.living needs mode ecological`.
- **Keep the engine lean.** The engine crate has no `unsafe` code and few dependencies. Ask before adding one, and never add one that could change the arithmetic of a run.
- **Match the file you edit.** There is no `rustfmt` configuration, and the code keeps longer lines than `cargo fmt` would. Do not reformat files you did not otherwise change.
- **Commands speak JSON.** A new `em` command takes `--json` and then prints exactly one JSON document on stdout, with `{"error": "..."}` and exit code 1 on failure. If agents should use it, add it to the MCP tools in `crates/cli/src/mcp.rs` and to `AGENTS.md`.

## Pull requests

Describe what changed and why. Say whether the simulation number changed, and if it did, which selfcheck case covers the new option. Keep a pull request to one change where you can.
