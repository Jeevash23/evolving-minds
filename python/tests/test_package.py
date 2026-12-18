"""Tests of the Python package against the real engine.

    python -m pytest python/tests          # or: python python/tests/test_package.py

They make small runs with the `em` program, so it has to be built first
(`cargo build --release`), or EM_BIN has to point at it.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evolving_minds as em  # noqa: E402

CONFIG = """
name: py-{arch}
world: {{ size: [32, 32], food_count: 96, fixity: 0.5 }}
population: 40
lifetime_ticks: 150
generations: 8
brain: {{ architecture: {arch}, max_hidden: 8 }}
log: {{ checkpoint_every: 4, replay_every: 0 }}
"""

ECO = """
name: py-eco
mode: ecological
world: { size: [32, 32], food_count: 120, fixity: 0.5 }
population: 96
lifetime_ticks: 200
generations: 9
brain: { architecture: recurrent, max_hidden: 8 }
body: { social_vision: true }
predators: { count: 4, evolved: true }
genome: { mutation_sigma: 0.05 }
ecology: { reproduce_at: 45, child_energy: 20, max_age: 500 }
log: { checkpoint_every: 3, replay_every: 0 }
"""

SWEEP = """
name: py-sweep
base: py-insect.yaml
seeds: 2
axes:
  world.fixity: [1.0, 0.5]
"""


def project(tmp: Path) -> Path:
    (tmp / "configs").mkdir()
    for arch in ("reflex", "insect"):
        (tmp / "configs" / f"py-{arch}.yaml").write_text(CONFIG.format(arch=arch))
    (tmp / "configs" / "py-sweep.sweep.yaml").write_text(SWEEP)
    (tmp / "configs" / "py-eco.yaml").write_text(ECO)
    return tmp


def make_run(tmp: Path, arch: str) -> em.Run:
    reply = em.cli("run", f"configs/py-{arch}.yaml", "--seeds", 2, "--out", "runs", "--threads", 2, cwd=tmp)
    return em.Run(tmp / reply["run_dir"])


def test_a_reflex_brain_can_be_worked_out_again_from_the_arrays(tmp: Path):
    """The strongest check there is of what the arrays mean: take the senses
    and the weights from a recording and compute every action again."""
    run = make_run(tmp, "reflex")
    assert run.seeds == [0, 1] and run.generations == 8 and run.checkpoints() == [4, 8]
    rec = run.record(seed=1, checkpoint=4)
    assert rec.matches_log is True, "generation 4 was logged by the run and the recording must equal it"
    assert rec.obs.shape == (150, 40, len(rec.obs_names)) and rec.act.shape == (150, 40, 3)
    assert rec.units.shape == (150, 40, 0), "a reflex brain has nothing inside"
    w = rec.matrix("obs>act")  # [creatures, 3 actions, senses]
    assert w.shape == (40, 3, len(rec.obs_names))
    bias = np.asarray(rec.state0[:, w.shape[1] * w.shape[2] :])  # the bias follows its matrix
    again = em.squash(np.einsum("nkj,tnj->tnk", w, rec.obs) + bias[None])
    alive = rec.alive
    assert alive.any() and np.abs(again - rec.act)[alive].max() < 1e-4
    # Bites in the arrays are the bites in the summary.
    assert abs(rec.bites[:, :, 0].sum() / rec.creatures - rec.lived["mean_good_bites"]) < 1e-5
    assert int(alive[-1].sum()) >= rec.lived["survivors"]
    assert rec.sense("energy").shape == (150, 40)


def test_an_insect_brain_has_groups_weights_and_lesions(tmp: Path):
    run = make_run(tmp, "insect")
    rec = run.record(checkpoint=4, weights_every=50)
    assert list(rec.groups) == ["state", "assoc", "valence", "reward"]
    assert rec.group("assoc").shape == (150, 40, 16) and rec.units.shape[2] == sum(s.stop - s.start for s in rec.groups.values())
    # The association layer is a sparse code between 0 and 1.
    assoc = rec.group("assoc")[rec.alive]
    assert assoc.min() >= 0.0 and assoc.max() <= 1.0
    # Only the output weights of the association layer change in life.
    assert [n for n, m in rec.matrices.items() if m["changes_in_life"]] == ["assoc>valence"]
    moving = rec.weights("assoc>valence")
    assert moving.shape == (4, 40, 2, 16) and list(rec.weight_ticks) == [0, 50, 100, 150]
    assert np.array_equal(moving[0], rec.matrix("assoc>valence")), "the first snapshot is the brain at birth"
    assert not np.array_equal(moving[0], moving[-1]), "an intact brain changes its weights"
    try:
        rec.weights("obs>assoc")
        raise AssertionError("obs>assoc does not change in life")
    except KeyError:
        pass
    # With plasticity off the same weights stand still and the life is not in the log.
    cut = run.record(checkpoint=4, weights_every=50, lesion="plasticity")
    still = cut.weights("assoc>valence")
    assert cut.matches_log is None and np.array_equal(still[0], still[-1])
    assert cut.path != rec.path and {r.lesion for r in run.recordings()} == {"none", "plasticity"}
    # The population after the last generation was never lived by the run.
    assert run.record().matches_log is None
    # Logs.
    series = run.series("foraging")
    assert sorted(series) == [0, 1] and len(series[0]) == 8
    try:
        table = run.table(0)
        assert len(table) == 8 and "foraging" in table.columns
        assert abs(table["foraging"][3] - series[0][3]) < 1e-12
    except ImportError:
        print("  (pandas or pyarrow not installed: Run.table not tested)")
    assert run.status()["seeds_complete"] == 2
    # The home test gives the old verdict and the stricter one beside it.
    verdict = run.home(seed=0)["verdict"]
    assert verdict["chooses_by_cue"] == (verdict["worst_approach_share"] > 0.5)
    assert verdict["chooses_by_cue_strict"] == (verdict["worst_approach_share"] > 0.6)
    counted = run.learners(home=True)["all"]["home"]
    assert counted["chooses_by_cue_strict"] <= counted["chooses_by_cue"]
    # The stricter verdict leads, and the old one leads when asked for.
    assert verdict["headline"] == {"verdict": "strict", "threshold": 0.6, "chooses_by_cue": verdict["chooses_by_cue_strict"], "learns_at_home": verdict["learns_at_home_strict"]}
    assert counted["headline"]["verdict"] == "strict" and counted["headline"]["chooses_by_cue"] == counted["chooses_by_cue_strict"]
    old = run.home(seed=0, verdict="old")["verdict"]
    assert old["headline"]["verdict"] == "old" and old["headline"]["chooses_by_cue"] == old["chooses_by_cue"]
    assert {k: v for k, v in old.items() if k != "headline"} == {k: v for k, v in verdict.items() if k != "headline"}
    assert run.learners(home=True, verdict="old")["all"]["home"]["headline"]["chooses_by_cue"] == counted["chooses_by_cue"]


def test_food_predators_and_an_ecological_epoch(tmp: Path):
    reply = em.cli("run", "configs/py-eco.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
    run = em.Run(tmp / reply["run_dir"])
    rec = run.record(checkpoint=6)
    assert rec.ecological and rec.matches_log is True
    assert rec.food_pos.shape == (200, 120, 2) and rec.food_type.shape == (200, 120) and int(rec.food_left.max()) >= 1
    assert rec.pred_pos.shape == (200, 4, 2) and rec.pred_rest.dtype == bool
    # Food that can be seen lies inside the world.
    seen = np.asarray(rec.food_left) > 0
    assert seen.any() and np.asarray(rec.food_pos)[seen].min() >= 0.0 and np.asarray(rec.food_pos)[seen].max() <= 32.0
    # A slot is empty exactly where it has no identity.
    assert np.array_equal(np.asarray(rec.id) >= 0, rec.alive)
    born = rec.births
    assert len(born["tick"]) == rec.layout["births"] > 0 and born["state"].shape == (len(born["tick"]), rec.state0.shape[1])
    # Follow one newborn: it lives in one slot, from the first tick it senses.
    k = int(np.argmin(born["tick"]))
    ticks, slot = rec.life(int(born["id"][k]))
    assert slot == int(born["slot"][k]) and ticks[0] == int(born["tick"][k]) and np.all(np.diff(ticks) == 1)
    assert rec.units[ticks, slot].shape == (len(ticks), rec.units.shape[2])
    # Its parent was alive in the recording or before it.
    assert int(born["parent"][k]) < int(born["id"][k])


def test_two_food_regions_are_in_the_recording_and_the_niches(tmp: Path):
    (tmp / "configs" / "py-regions.yaml").write_text(ECO.replace("py-eco", "py-regions").replace("fixity: 0.5", "fixity: 1.0, regions: 2"))
    reply = em.cli("run", "configs/py-regions.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
    run = em.Run(tmp / reply["run_dir"])
    rec = run.record(checkpoint=6)
    assert rec.regions == 2 and rec.matches_log is True
    # Each half of the world pays for its own cue, and the two differ.
    good = rec.food_good
    left = np.asarray(rec.food_pos)[:, :, 0] < 16.0
    assert good.shape == rec.food_type.shape
    assert np.all(good[left] == rec.layout["world"]["good_late_by_region"][0]) and np.all(good[~left] == rec.layout["world"]["good_late_by_region"][1])
    assert sorted(rec.layout["world"]["good_late_by_region"]) == [0, 1]
    # Good bites were taken only from food that pays where it lies.
    niches = run.niches(seed=0, lives=1)
    assert niches["regions"] == 2 and len(niches["seeds"][0]["by_region"]["regions"]) == 2
    assert run.openness(seed=0, window=2)["seeds"][0]["steps"] == 9


def test_a_heritable_diet_is_in_the_recording_and_the_niches(tmp: Path):
    text = ECO.replace("py-eco", "py-diet").replace("fixity: 0.5", "bad_bite_energy: 1.0").replace("genome: { mutation_sigma: 0.05 }", "genome: { mutation_sigma: 0.05, diet: true }")
    (tmp / "configs" / "py-diet.yaml").write_text(text)
    reply = em.cli("run", "configs/py-diet.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
    run = em.Run(tmp / reply["run_dir"])
    rec = run.record(checkpoint=6)
    assert rec.has_diet and rec.matches_log is True
    diet = rec.diet
    assert diet.shape == (rec.creatures,) and float(diet.min()) >= 0.0 and float(diet.max()) <= 1.0
    # The diet gene is the last gene, and a gene of zero is an even diet.
    assert float(rec.diet_share(0.0)) == 0.5 and np.allclose(diet, rec.diet_share(np.asarray(rec.genomes)[:, -1]))
    assert rec.diet_share(np.asarray(rec.births["genome"])[:, -1]).shape == (rec.layout["births"],)
    # The log has the diet for every epoch, and em niches gives its spread.
    assert len(run.series("diet_mean")[0]) == 9 and len(run.series("diet_spread")[0]) == 9
    niches = run.niches(seed=0, lives=1)
    assert niches["diet"] is True and sum(niches["seeds"][0]["diets"]["histogram"]) == niches["seeds"][0]["creatures"]
    # A diet in a world with regions needs world.good_with_diet. The config
    # is refused without it, and runs and records with it.
    (tmp / "configs" / "py-diet-regions.yaml").write_text(text.replace("py-diet", "py-diet-regions").replace("bad_bite_energy: 1.0", "bad_bite_energy: 1.0, regions: 2"))
    try:
        em.cli("config", "configs/py-diet-regions.yaml", cwd=tmp)
        raise AssertionError("a diet with regions was accepted without world.good_with_diet")
    except em.EmError as e:
        assert "good_with_diet" in str(e)
    (tmp / "configs" / "py-diet-regions.yaml").write_text(text.replace("py-diet", "py-diet-regions").replace("bad_bite_energy: 1.0", "bad_bite_energy: 1.0, regions: 2, good_with_diet: true"))
    reply = em.cli("run", "configs/py-diet-regions.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
    both = em.Run(tmp / reply["run_dir"]).record(checkpoint=6)
    assert both.has_diet and both.regions == 2 and both.matches_log is True


def test_a_diet_over_three_and_four_food_types_gives_every_share(tmp: Path):
    # The shares from the genes, by hand. Equal genes are an even diet and
    # a gene 3 above the others is a diet of that type alone.
    shares = em.Recording.diet_shares
    assert np.allclose(shares([0.4, 0.4, 0.4]), 1 / 3) and np.allclose(shares([[2.0, -1.0, -1.0, -1.0]]), [[1, 0, 0, 0]])
    assert np.allclose(shares([0.0, 0.0, -9.0]), [0.5, 0.5, 0.0]) and np.allclose(shares([0.3, 0.0, 0.0]), [1 / 3 + 0.2 / 3, 1 / 3 - 0.1 / 3, 1 / 3 - 0.1 / 3])
    for types in (3, 4):
        name = f"py-diet{types}"
        text = ECO.replace("py-eco", name).replace("fixity: 0.5", f"bad_bite_energy: 1.0, food_types: {types}").replace("genome: { mutation_sigma: 0.05 }", "genome: { mutation_sigma: 0.05, diet: true }")
        (tmp / "configs" / f"{name}.yaml").write_text(text)
        reply = em.cli("run", f"configs/{name}.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
        run = em.Run(tmp / reply["run_dir"])
        rec = run.record(checkpoint=6)
        assert rec.has_diet and rec.matches_log is True and rec.diet_genes == types and rec.layout["diet_genes"] == types
        diet = rec.diet
        assert diet.shape == (rec.creatures, types) and float(diet.min()) >= 0.0 and np.allclose(diet.sum(axis=1), 1.0, atol=1e-5)
        assert rec.diet_shares(np.asarray(rec.births["genome"])[:, -types:]).shape == (rec.layout["births"], types)
        # The log has a mean share for each type, and they add up to one.
        by_type = np.array([run.series(f"diet_share_{t}")[0] for t in range(types)])
        assert by_type.shape == (types, 9) and np.allclose(by_type.sum(axis=0), 1.0) and len(run.series("diet_spread")[0]) == 9
        # em niches works the shares out in the engine. The creatures alive
        # at the first tick of the recording are the ones it tested.
        niches = run.niches(seed=0, checkpoint=6, lives=1)
        seed = niches["seeds"][0]
        alive = np.asarray(rec.alive)[0].astype(bool)
        assert niches["diet"] is True and niches["food_types"] == types and seed["creatures"] == int(alive.sum())
        assert np.allclose(seed["diets"]["mean_share"], diet[alive].mean(axis=0), atol=2e-6), (seed["diets"]["mean_share"], diet[alive].mean(axis=0))
        assert [sum(h) for h in seed["diets"]["histograms"]] == [seed["creatures"]] * types
        assert sum(k["creatures"] for k in seed["diet_by_kind"]) == seed["creatures"] and len(seed["diet_by_kind"][0]["mean_shares"]) == types
        assert len(seed["mean_end_energy"]) == types


def test_the_three_worlds_that_ask_for_an_ability_are_in_the_recording(tmp: Path):
    eco = ECO.replace("body: { social_vision: true }\npredators: { count: 4, evolved: true }\n", "")
    worlds = {"hidden": "food_shown_ticks: 15, food_hidden_ticks: 25", "walls": "walls: 24, wall_length: 3.0", "nest": "nest_radius: 3.0"}
    for name, setting in worlds.items():
        for mode, text in (("eco", eco), ("gen", eco.replace("mode: ecological\n", "").replace("ecology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n", ""))):
            run_name = f"py-{name}-{mode}"
            (tmp / "configs" / f"{run_name}.yaml").write_text(text.replace("py-eco", run_name).replace("fixity: 0.5", f"fixity: 1.0, {setting}"))
            reply = em.cli("run", f"configs/{run_name}.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
            run = em.Run(tmp / reply["run_dir"])
            rec = run.record(checkpoint=6)
            assert rec.matches_log is True, run_name
            outside = np.asarray(rec.obs)[:, :, : rec.layout["obs_names"].index("energy")]
            alive = np.asarray(rec.alive).astype(bool)
            if name == "hidden":
                hidden = rec.food_hidden
                assert hidden.shape == (rec.ticks,) and not hidden[:15].any() and hidden[15:40].all() and not hidden[40]
                # Every creature senses the same empty world while food is
                # hidden, and food is seen while it is shown.
                dark = outside[hidden][alive[hidden]]
                assert (dark == dark[0]).all() and not (outside[~hidden][alive[~hidden]] == dark[0]).all()
                # Hidden food is still bitten.
                assert np.asarray(rec.bites)[hidden].sum() > 0
            else:
                assert not rec.food_hidden.any()
            if name == "walls":
                walls = rec.walls
                assert walls.shape == (24, 4) and np.allclose(np.abs(walls[:, 2:] - walls[:, :2]).sum(axis=1), 3.0)
                assert len(run.series("wall_bumps")[0]) == 9 and min(run.series("wall_bumps")[0]) > 0
            else:
                assert rec.walls.shape == (0, 4)
            if name == "nest":
                carried, nest, pos = np.asarray(rec.carried), np.asarray(rec.nest), np.asarray(rec.pos)
                assert carried.shape == (rec.ticks, rec.creatures) and nest.shape == (rec.ticks, rec.creatures, 2) and carried.min() >= 0 and carried.max() > 0
                # Whoever holds something when it senses is away from home.
                size = np.asarray(rec.layout["world"]["size"])
                apart = np.abs(pos - nest)
                apart = np.minimum(apart, size - apart)
                assert ((apart**2).sum(axis=2)[(carried > 0) & alive] > 9.0 - 1e-3).all()
                assert rec.layout["world"]["nest_radius"] == 3.0 and len(run.series("nest_banked_share")[0]) == 9
            # The other tools read such a run.
            assert em.cli("niches", run.path, "--seed", 0, "--lives", 1, cwd=tmp)["seeds"][0]["creatures"] > 0


def test_the_second_round_of_the_three_worlds_is_in_the_recording(tmp: Path):
    eco = ECO.replace("body: { social_vision: true }\npredators: { count: 4, evolved: true }\n", "")
    gen = eco.replace("mode: ecological\n", "").replace("ecology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n", "")
    worlds = {
        "held": ("food_shown_ticks: 5, food_hidden_ticks: 15, held_ticks: 7", gen),
        "pockets": ("pockets: true, wall_length: 2.5", gen.replace("food_count: 120", "food_count: 12")),
        "hand": ("pockets: true, wall_length: 2.5, pocket_hand: true", eco.replace("food_count: 120", "food_count: 12")),
        "sites": ("nest_radius: 3.0, nest_sites: 3, nest_clear: 5.0", eco),
    }
    for name, (setting, text) in worlds.items():
        run_name = f"py-round2-{name}"
        (tmp / "configs" / f"{run_name}.yaml").write_text(text.replace("py-eco", run_name).replace("fixity: 0.5", f"fixity: 1.0, {setting}"))
        reply = em.cli("run", f"configs/{run_name}.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
        run = em.Run(tmp / reply["run_dir"])
        rec = run.record(checkpoint=6)
        assert rec.matches_log is True, run_name
        world = rec.layout["world"]
        pos, heading, alive = np.asarray(rec.pos), np.asarray(rec.heading), np.asarray(rec.alive).astype(bool)
        if name == "held":
            assert world["held_ticks"] == 7
            # In the 7 ticks from the start of every turn of 20 nobody turns or moves.
            held = np.arange(rec.ticks - 1) % 20 < 7
            same = (pos[1:] == pos[:-1]).all(axis=2) & (heading[1:] == heading[:-1]).all(axis=2)
            both = alive[1:] & alive[:-1]
            assert same[held][both[held]].all() and not same[~held][both[~held]].all()
            assert rec.nest_sites.shape == (0, 2)
        if name in ("pockets", "hand"):
            walls, food = rec.walls, np.asarray(rec.food_pos)
            assert walls.shape == (12 * (4 if name == "hand" else 3), 4) and world["pockets"] is True
            assert np.allclose(np.abs(walls[:, 2:] - walls[:, :2]).sum(axis=1), 2.5) and world["pocket_hand"] == (name == "hand") and world["hand"] in ("left", "right")
            # The walls are those of the first tick, round where the food lay then.
            per = walls.shape[0] // 12
            mid = 0.5 * (walls[:, :2] + walls[:, 2:]).reshape(12, per, 2)
            size = np.asarray(world["size"])
            apart = np.abs(mid - food[0][:, None, :])
            apart = np.minimum(apart, size - apart)
            assert (apart.max(axis=2) <= 0.625 * 2.5 + 1e-3).all()
            assert run.series("wall_bumps")[0][0] > 0
        if name == "sites":
            sites, nest, food = rec.nest_sites, np.asarray(rec.nest), np.asarray(rec.food_pos)
            assert sites.shape == (3, 2) and world["nest_clear"] == 5.0
            assert (nest[:, :, None, :] == sites[None, None, :, :]).all(axis=3).any(axis=2)[alive].all()
            size = np.asarray(world["size"])
            apart = np.abs(food[:, :, None, :] - sites[None, None, :, :])
            apart = np.minimum(apart, size - apart)
            assert ((apart**2).sum(axis=3) >= 25.0 - 1e-3).all()
        assert em.cli("niches", run.path, "--seed", 0, "--lives", 1, cwd=tmp)["seeds"][0]["creatures"] > 0


def test_a_lineage_is_relived_once_and_stored(tmp: Path):
    text = CONFIG.format(arch="recurrent").replace("py-recurrent", "py-relive").replace("replay_every: 0", "replay_every: 0, lineage: false")
    (tmp / "configs" / "py-relive.yaml").write_text(text)
    reply = em.cli("run", "configs/py-relive.yaml", "--seeds", 2, "--out", "runs", "--threads", 1, cwd=tmp)
    run = em.Run(tmp / reply["run_dir"])
    assert run.openness(seed=0, window=2)["seeds"][0]["lineage"] == "none"
    stored = run.relive()
    assert (stored["written"], stored["kept"], stored["failed"]) == (2, 0, 0)
    assert (run.seed_dir(1) / "lineage.relived").stat().st_size == 51 + 7 * 40
    seed = run.openness(seed=0, window=2)["seeds"][0]
    assert seed["lineage"] == "lineage.relived" and len(seed["series"]["persistent"]) == 6
    assert run.relive()["kept"] == 2


def test_openness_reads_a_compact_lineage(tmp: Path):
    text = CONFIG.format(arch="recurrent").replace("py-recurrent", "py-compact").replace("replay_every: 0", "replay_every: 0, lineage: false, compact_lineage: true")
    (tmp / "configs" / "py-compact.yaml").write_text(text)
    reply = em.cli("run", "configs/py-compact.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
    run = em.Run(tmp / reply["run_dir"])
    assert (run.seed_dir(0) / "lineage.compact").stat().st_size == 51 + 7 * 40 and not (run.seed_dir(0) / "lineage.parquet").exists()
    read = run.openness(seed=0, window=2)["seeds"][0]
    again = run.openness(seed=0, window=2, relive=True)["seeds"][0]
    assert read["lineage"] == "lineage.compact" and again["lineage"] == "relived"
    assert read["series"] == again["series"] and len(read["series"]["persistent"]) == 6


def test_predators_that_live_in_the_world_are_a_second_population(tmp: Path):
    text = ECO.replace("py-eco", "py-living").replace("predators: { count: 4, evolved: true }", "predators: { count: 4, living: { slots: 12, architecture: reflex, start_energy: 20, catch_energy: 12, reproduce_at: 30, child_energy: 14 } }")
    (tmp / "configs" / "py-living.yaml").write_text(text)
    reply = em.cli("run", "configs/py-living.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
    run = em.Run(tmp / reply["run_dir"])
    rec = run.record(checkpoint=6)
    assert rec.predators_live and rec.matches_log is True
    assert rec.layout["predator_brain"]["name"] == "reflex" and rec.brain == "recurrent"
    alive = rec.pred_alive
    assert alive.shape == (200, 12) and alive.any()
    # A slot is empty exactly where it has no identity and no energy.
    assert np.array_equal(np.asarray(rec.pred_id) >= 0, alive) and np.array_equal(np.asarray(rec.pred_energy) > 0, alive)
    assert rec.pred_obs.shape == (200, 12, rec.obs.shape[2]) and rec.pred_genomes.shape[1] != rec.genomes.shape[1]
    assert len(rec.pred_births["tick"]) == rec.layout["predator_births"]
    # The log counts them and em openness reads their own lineage.
    counted = run.series("predators_alive")[0]
    seed = run.openness(seed=0, window=2)["seeds"][0]
    assert seed["predators"]["series"]["alive"] == counted and len(counted) == 9
    # A test keeps the run's predators only when asked.
    assert "predators" not in run.home(seed=0, checkpoint=6)
    kept = run.home(seed=0, checkpoint=6, predators=True)
    assert kept["predators"]["kind"] == "living" and kept["predators"]["at_home"] == counted[5]
    plain = run.score(seed=0)
    assert "predators" not in plain and "index_mean" in plain["score"]


def test_a_brain_that_can_grow_logs_its_units(tmp: Path):
    text = CONFIG.format(arch="grow").replace("max_hidden: 8", "max_hidden: 8, start_hidden: 2").replace("generations: 8", "generations: 8\ngenome: { structure_rate: 0.5 }")
    (tmp / "configs" / "py-grow.yaml").write_text(text)
    reply = em.cli("run", "configs/py-grow.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
    run = em.Run(tmp / reply["run_dir"])
    units, most = run.series("units_mean")[0], run.series("units_max")[0]
    assert len(units) == 8 and units[0] == 2.0 and most[0] == 2.0 and max(most) <= 8.0
    assert any(u != 2.0 for u in units), units
    # A recording shows which units a creature has: a unit that does not
    # exist has a gain of zero and is silent throughout.
    rec = run.record(checkpoint=4)
    assert rec.brain == "grow" and rec.matches_log is True
    gain = rec.layout["groups"][1]["gain_offset"]
    exists = np.asarray(rec.state0)[:, gain:gain + 8] != 0.0
    assert exists.sum(axis=1).min() >= 1 and np.all(np.asarray(rec.group("hidden"))[:, ~exists] == 0.0)
    assert run.openness(seed=0, window=2)["seeds"][0]["complexity"]["units_first"] == 2.0


def test_a_plastic_brain_that_can_grow_has_a_rate_for_each_mutation(tmp: Path):
    rates = "genome: { structure_on_rate: 0.2, structure_copy_rate: 0.2, structure_remove_rate: 0.1 }"
    text = CONFIG.format(arch="grow-plastic").replace("max_hidden: 8", "max_hidden: 8, start_hidden: 2").replace("generations: 8", "generations: 8\n" + rates)
    (tmp / "configs" / "py-grow-plastic.yaml").write_text(text)
    reply = em.cli("run", "configs/py-grow-plastic.yaml", "--seeds", 1, "--out", "runs", "--threads", 1, cwd=tmp)
    run = em.Run(tmp / reply["run_dir"])
    units, most = run.series("units_mean")[0], run.series("units_max")[0]
    assert len(units) == 8 and units[0] == 2.0 and most[0] == 2.0 and max(most) <= 8.0
    assert any(u != 2.0 for u in units), units
    # It is a plastic brain: the home test can switch its learning off, and
    # a recording holds its weights as they change.
    rec = run.record(checkpoint=4)
    assert rec.brain == "grow-plastic" and rec.matches_log is True
    gain = rec.layout["groups"][1]["gain_offset"]
    exists = np.asarray(rec.state0)[:, gain:gain + 8] != 0.0
    assert exists.sum(axis=1).min() >= 1 and np.all(np.asarray(rec.group("hidden"))[:, ~exists] == 0.0)
    lesions = {life["lesion"] for life in run.home(seed=0)["lives"]}
    assert lesions == {"intact", "plasticity off"}, lesions
    # The shared rate and the separate rates cannot be given together.
    (tmp / "configs" / "py-grow-both.yaml").write_text(text.replace("structure_on_rate: 0.2", "structure_on_rate: 0.2, structure_rate: 0.1"))
    try:
        em.cli("config", "configs/py-grow-both.yaml", cwd=tmp)
        raise AssertionError("both kinds of rate were accepted")
    except em.EmError as err:
        assert "Not both" in str(err), err


def test_a_sweep_gives_its_cells_by_setting(tmp: Path):
    em.cli("sweep", "configs/py-sweep.sweep.yaml", "--out", "runs", "--threads", 2, cwd=tmp)
    sweep = em.Sweep(tmp / "runs" / "py-sweep.sweep.json")
    assert len(sweep.cells) == 2 and len(sweep.runs()) == 2
    assert "fixity_0.5" in sweep.run(fixity=0.5).name
    assert len(sweep.report()["cells"]) == 2
    try:
        sweep.run(fixity=0.25)
        raise AssertionError("there is no such cell")
    except em.EmError:
        pass


def test_mistakes_are_said_plainly(tmp: Path):
    for wrong in (lambda: em.Recording(tmp), lambda: em.Run(tmp)):
        try:
            wrong()
            raise AssertionError("that folder is neither")
        except FileNotFoundError:
            pass
    try:
        em.cli("status", tmp / "nowhere")
        raise AssertionError("no such run")
    except em.EmError as e:
        assert str(e)
    assert abs(em.cli("fisher", "25/80", "33/80")["p_two_sided"] - 0.2496) < 5e-5
    assert np.allclose(em.squash([-9.0, 0.0, 1.0, 9.0]), [-1.0, 0.0, 28.0 / 36.0, 1.0])


def _run_all() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        with tempfile.TemporaryDirectory(prefix="em-py-") as d:
            test(project(Path(d)))
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed with {em.binary()}")


try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path: Path) -> Path:
        return project(tmp_path)
except ImportError:
    pass

if __name__ == "__main__":
    _run_all()
