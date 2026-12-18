"""A recording made by `em record`: one generation, tick by tick."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Recording formats this version reads.
FORMATS = (1,)


def squash(x):
    """The activation every brain uses: a rational stand-in for tanh, with
    its input held to [-3, 3] and its output in [-1, 1]. Use it to work a
    brain's activity out again from its weights and senses."""
    x = np.clip(np.asarray(x, dtype=np.float32), -3.0, 3.0)
    x2 = x * x
    return x * (27.0 + x2) / (27.0 + 9.0 * x2)


class Recording:
    """One generation of one seed, as arrays.

    Time comes first, then creature, then whatever the array holds.

        rec = Recording("runs/RUN/seed-000/recordings/gen-000300")
        rec.obs          # [ticks, creatures, senses]   what each creature sensed
        rec.units        # [ticks, creatures, units]    activity inside the brain
        rec.act          # [ticks, creatures, 3]        turn, thrust, bite
        rec.energy       # [ticks, creatures]
        rec.pos          # [ticks, creatures, 2]
        rec.heading      # [ticks, creatures, 2]
        rec.alive        # [ticks, creatures]           True while it lives
        rec.bites        # [ticks, creatures, 2]        good and bad bites in that tick
        rec.good_food    # [ticks]                      the food type that pays
        rec.food_pos     # [ticks, food items, 2]       with rec.food_type and rec.food_left

    Arrays are opened as memory maps, so a recording of any size opens at
    once and only what is used is read. Rows of a dead creature mean
    nothing: mask with `rec.alive`.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        layout = self.path / "layout.json"
        if not layout.is_file():
            raise FileNotFoundError(f"{self.path} is not a recording: it has no layout.json. Make one with `em record RUN_DIR`")
        self.layout = json.loads(layout.read_text())
        if self.layout.get("format") not in FORMATS:
            raise ValueError(f"{self.path} is recording format {self.layout.get('format')}, and this package reads {FORMATS}. Update the package or record again")
        self._arrays = {a["name"]: a for a in self.layout["arrays"]}
        self._open: dict[str, np.ndarray] = {}
        self.obs_names: list[str] = self.layout["obs_names"]
        self.act_names: list[str] = self.layout["act_names"]
        self.ticks: int = self.layout["ticks"]
        self.creatures: int = self.layout["creatures"]
        self.brain: str = self.layout["brain"]
        self.seed: int = self.layout["seed"]
        self.generation: int = self.layout["generation"]
        self.lesion: str = self.layout["lesion"]
        #: Ticks at which `weights` holds a snapshot.
        self.weight_ticks = np.array(self.layout["weight_ticks"], dtype=np.int64)
        #: Survivors, bites and foraging of this life.
        self.lived: dict = self.layout["lived"]
        #: True if the life equals the run's own log of this generation,
        #: None if the run has no log of it (a lesioned life, or the
        #: population after the last generation).
        self.matches_log = self.layout["matches_log"]
        self._groups = {g["name"]: g for g in self.layout["groups"]}
        self._matrices = {m["name"]: m for m in self.layout["matrices"]}

    def __repr__(self) -> str:
        cut = "" if self.lesion == "none" else f", lesion {self.lesion}"
        return f"Recording({self.layout['config']} seed {self.seed} generation {self.generation}: {self.creatures} creatures, {self.ticks} ticks, {self.brain} brain{cut})"

    # ---- arrays ----

    def array(self, name: str) -> np.ndarray:
        """An array by name, as a read-only memory map."""
        if name not in self._arrays:
            raise KeyError(f"no array '{name}'. This recording has {', '.join(self._arrays)}")
        if name not in self._open:
            spec = self._arrays[name]
            if 0 in spec["shape"]:
                # An empty array has no bytes to map.
                self._open[name] = np.zeros(spec["shape"], dtype=spec["dtype"])
            else:
                self._open[name] = np.load(self.path / spec["file"], mmap_mode="r")
        return self._open[name]

    def describe(self) -> str:
        """Every array with its shape and what it holds."""
        return "\n".join(f"{a['name']:10} {str(tuple(a['shape'])):22} {a['what']}" for a in self.layout["arrays"])

    obs = property(lambda self: self.array("obs"))
    units = property(lambda self: self.array("units"))
    act = property(lambda self: self.array("act"))
    energy = property(lambda self: self.array("energy"))
    pos = property(lambda self: self.array("pos"))
    heading = property(lambda self: self.array("heading"))
    bites = property(lambda self: self.array("bites"))
    good_food = property(lambda self: self.array("good_food"))
    genomes = property(lambda self: self.array("genomes"))
    state0 = property(lambda self: self.array("state0"))

    food_pos = property(lambda self: self.array("food_pos"), doc="[ticks, food items, 2], x and y of every food item")
    food_type = property(lambda self: self.array("food_type"), doc="[ticks, food items], the type of each item, which is the cue it shows")
    food_left = property(lambda self: self.array("food_left"), doc="[ticks, food items], bites left. 0 is an item waiting to grow again")

    @property
    def has_diet(self) -> bool:
        """Whether creatures carry a heritable diet (`genome.diet`)."""
        return bool(self.layout.get("diet", False))

    @staticmethod
    def diet_share(gene) -> np.ndarray:
        """The share of food type 0 a creature can digest, from its diet
        gene, in a world with two food types. The share of type 1 is one
        minus this."""
        return 0.5 * (1.0 + squash(np.asarray(gene, dtype=np.float32)))

    @staticmethod
    def diet_shares(genes) -> np.ndarray:
        """[..., types]. The share of each of three or four food types a
        creature can digest, from its diet genes, one for each type in the
        last axis. Each gene is divided by 3 and added to the even share,
        and the shares are the nearest point to that where none is negative
        and they add up to one. It gives the engine's own numbers."""
        z = np.asarray(genes, dtype=np.float32).astype(np.float64)
        k = z.shape[-1]
        v = 1.0 / k + z / 3.0
        u = -np.sort(-v, axis=-1)
        over = np.cumsum(u, axis=-1) - 1.0
        cuts = over / np.arange(1, k + 1)
        keeps = u - cuts > 0.0
        last = k - 1 - np.argmax(keeps[..., ::-1], axis=-1)
        cut = np.take_along_axis(cuts, last[..., None], axis=-1)
        return np.maximum(v - cut, 0.0).astype(np.float32)

    @property
    def diet_genes(self) -> int:
        """Diet genes at the end of each genome: 0 without a diet, 1 with
        two food types, and one for each type with three or four."""
        if not self.has_diet:
            return 0
        types = int(self.layout["world"]["food_types"])
        return 1 if types <= 2 else types

    @property
    def diet(self) -> np.ndarray:
        """The diet of each creature present at the first tick. With two
        food types it is [creatures], the share of food type 0 a creature
        can digest, from the diet gene, the last gene of the genome. With
        three or four food types it is [creatures, types], the share of
        every type, from the last genes of the genome, one for each type.
        In an ecological recording a slot can change hands, so for a
        creature born during it use `diet_share(births["genome"][:, -1])`
        with two types and `diet_shares(births["genome"][:, -types:])`
        with more."""
        if not self.has_diet:
            raise ValueError("this run has no heritable diet (genome.diet)")
        d = self.diet_genes
        if d == 1:
            return self.diet_share(np.asarray(self.genomes)[:, -1])
        return self.diet_shares(np.asarray(self.genomes)[:, -d:])

    @property
    def food_hidden(self) -> np.ndarray:
        """[ticks], bool. Whether all food was hidden from sight and smell
        at each tick, in a memory world (`world.food_hidden_ticks`). False
        throughout in any other world. Hidden food is still in `food_pos`
        and can be bitten."""
        world = self.layout["world"]
        shown, hidden = int(world.get("food_shown_ticks", 0)), int(world.get("food_hidden_ticks", 0))
        ticks = np.arange(self.ticks)
        return (ticks % (shown + hidden) >= shown) if hidden else np.zeros(self.ticks, dtype=bool)

    @property
    def walls(self) -> np.ndarray:
        """[walls, 4]. The walls of the recorded generation or epoch in a
        detour world (`world.walls`), each as x and y of one end and x and y
        of the other. Empty in any other world. A wall near an edge of the
        world runs past it and comes back on the other side. In a world of
        pockets (`world.pockets`) they are the walls as they stood at the
        first tick, three or four for each food item in the order of the
        items. A pocket goes with its item when the item grows back, and
        that is not recorded."""
        world = self.layout["world"]
        half = 0.5 * float(world.get("wall_length", 0.0))
        rows = [[w["x"], w["y"] - half, w["x"], w["y"] + half] if w["upright"] else [w["x"] - half, w["y"], w["x"] + half, w["y"]] for w in world.get("walls", [])]
        return np.asarray(rows, dtype=np.float32).reshape(-1, 4)

    @property
    def nest_sites(self) -> np.ndarray:
        """[nests, 2]. The nests of a homing world with `world.nest_sites`.
        Empty in any other world. `nest` gives the home of each creature,
        which is one of these."""
        return np.asarray([[p["x"], p["y"]] for p in self.layout["world"].get("nest_sites", [])], dtype=np.float32).reshape(-1, 2)

    carried = property(lambda self: self.array("carried"), doc="[ticks, creatures]. Only in a homing world (`world.nest_radius`): the energy each creature holds from its bites and has not brought home")
    nest = property(lambda self: self.array("nest"), doc="[ticks, creatures, 2]. Only in a homing world: x and y of the home of the creature in each slot")

    @property
    def regions(self) -> int:
        """Food regions of the world (`world.regions`). 1 unless the config
        asks for more."""
        return int(self.layout["world"].get("regions", 1))

    def region_of(self, x) -> np.ndarray:
        """The region each x lies in: the upright strip of the world it
        falls in. All zeros in a world with one region."""
        width = float(self.layout["world"]["size"][0])
        strip = (np.asarray(x, dtype=np.float32) * np.float32(self.regions / width)).astype(np.int64)
        return np.minimum(strip, self.regions - 1)

    @property
    def food_good(self) -> np.ndarray:
        """[ticks, food items]. The food type that pays where each item
        lies. With one region it is `good_food` for every item. With more,
        each further region pays for the next type."""
        types = int(self.layout["world"]["food_types"])
        region = self.region_of(np.asarray(self.food_pos)[:, :, 0])
        return ((np.asarray(self.good_food).astype(np.int64)[:, None] + region) % types).astype(np.uint8)

    @property
    def pred_pos(self) -> np.ndarray:
        """[ticks, predators, 2]. Only in a world with predators."""
        return self.array("pred_pos")

    @property
    def pred_rest(self) -> np.ndarray:
        """[ticks, predators], True while a predator rests after a catch."""
        return self.array("pred_rest").astype(bool)

    @property
    def predators_live(self) -> bool:
        """Whether predators live in the world (`predators.living`): they
        then have energy, are born and die, and a slot can be empty."""
        return bool(self.layout.get("predators_live_in_the_world", False))

    pred_obs = property(lambda self: self.array("pred_obs"), doc="[ticks, predators, senses]. Only for predators with brains")
    pred_act = property(lambda self: self.array("pred_act"), doc="[ticks, predators, 3]. Turn and thrust. Only for predators with brains")
    pred_units = property(lambda self: self.array("pred_units"), doc="[ticks, predators, units] inside each predator's brain. See layout['predator_brain']")
    pred_state0 = property(lambda self: self.array("pred_state0"), doc="[predators, state], each predator's brain when the recording starts")
    pred_genomes = property(lambda self: self.array("pred_genomes"), doc="[predators, genes]")
    pred_energy = property(lambda self: self.array("pred_energy"), doc="[ticks, predators]. Only where predators live in the world")
    pred_id = property(lambda self: self.array("pred_id"), doc="[ticks, predators], -1 for an empty slot. Only where predators live in the world")

    @property
    def pred_alive(self) -> np.ndarray:
        """[ticks, predators] as booleans. Only where predators live in the world."""
        return np.asarray(self.array("pred_alive")).astype(bool)

    @property
    def pred_births(self) -> dict[str, np.ndarray]:
        """Predators born during the recording, where they live in the
        world: `tick`, `slot`, `id`, `parent`, `state` and `genome`."""
        return {k: self.array(f"pred_birth_{k}") for k in ("tick", "slot", "id", "parent", "state", "genome")}

    @property
    def ecological(self) -> bool:
        """True if this is an epoch of an ecological run, where creatures
        are born and die inside the world and the second axis is a slot."""
        return self.layout.get("mode") == "ecological"

    @property
    def id(self) -> np.ndarray:
        """[ticks, slots], the identity of the creature in each slot, or -1
        for an empty slot. Only in an ecological recording, where a slot is
        used again after a death."""
        return self.array("id")

    @property
    def births(self) -> dict[str, np.ndarray]:
        """Creatures born during an ecological recording: `tick` (the first
        tick it senses), `slot`, `id`, `parent`, and its `state` and
        `genome` at birth."""
        return {k: self.array(f"birth_{k}") for k in ("tick", "slot", "id", "parent", "state", "genome")}

    def life(self, creature_id: int) -> tuple[np.ndarray, int]:
        """The ticks at which one creature of an ecological recording is
        alive, and the slot it lives in: `ticks, slot = rec.life(id)`, then
        `rec.units[ticks, slot]` is its activity."""
        ticks, slots = np.nonzero(np.asarray(self.id) == creature_id)
        if len(ticks) == 0:
            raise KeyError(f"no creature {creature_id} in this recording")
        return ticks, int(slots[0])

    @property
    def alive(self) -> np.ndarray:
        """[ticks, creatures], True while the creature lives."""
        return self.array("alive").astype(bool)

    # ---- senses ----

    def sense(self, name: str) -> np.ndarray:
        """One sense by name, [ticks, creatures]. Names are in `obs_names`,
        for example "taste", "energy" or "ray3 cue1"."""
        if name not in self.obs_names:
            raise KeyError(f"no sense '{name}'. The senses are {', '.join(self.obs_names)}")
        return self.obs[:, :, self.obs_names.index(name)]

    # ---- units ----

    @property
    def groups(self) -> dict[str, slice]:
        """Where each group of units sits in the last axis of `units`."""
        return {name: slice(g["units_start"], g["units_start"] + g["len"]) for name, g in self._groups.items() if g["units_start"] is not None}

    def group(self, name: str) -> np.ndarray:
        """Activity of one group of units, [ticks, creatures, units of the
        group]. Group names are the keys of `groups`."""
        if name not in self.groups:
            raise KeyError(f"no group '{name}' inside the {self.brain} brain. Its groups are {', '.join(self.groups)}")
        return self.units[:, :, self.groups[name]]

    # ---- weights ----

    @property
    def matrices(self) -> dict[str, dict]:
        """Every weight matrix of the brain: its shape, the groups it joins
        and whether it changes during life."""
        return {name: {"rows": m["rows"], "cols": m["cols"], "from": m["src"], "to": m["dst"], "from_start": m["src_start"], "changes_in_life": m["changes_in_life"]} for name, m in self._matrices.items()}

    def _matrix(self, name: str) -> dict:
        if name not in self._matrices:
            raise KeyError(f"no matrix '{name}' in the {self.brain} brain. Its matrices are {', '.join(self._matrices)}")
        return self._matrices[name]

    def matrix(self, name: str) -> np.ndarray:
        """A weight matrix at birth, [creatures, to, from].

        `matrix("obs>assoc")[i, k, j]` is the weight from sense j to
        association unit k in creature i. Where a matrix reads only part of
        its source group, column 0 is unit `matrices[name]["from_start"]`
        of that group.
        """
        m = self._matrix(name)
        flat = self.state0[:, m["state_offset"] : m["state_offset"] + m["rows"] * m["cols"]]
        # Stored column by column: the weights leaving one source unit sit together.
        return np.asarray(flat).reshape(self.creatures, m["cols"], m["rows"]).transpose(0, 2, 1)

    def weights(self, name: str) -> np.ndarray:
        """A matrix that changes during life, at each tick of
        `weight_ticks`: [snapshots, creatures, to, from]."""
        m = self._matrix(name)
        if not m["changes_in_life"]:
            raise KeyError(f"'{name}' does not change during life, so it was recorded once. Use matrix('{name}'). The ones that change are {', '.join(n for n, x in self._matrices.items() if x['changes_in_life']) or 'none in this brain'}")
        at = m["weights_start"]
        flat = self.array("weights")[:, :, at : at + m["rows"] * m["cols"]]
        return np.asarray(flat).reshape(len(self.weight_ticks), self.creatures, m["cols"], m["rows"]).transpose(0, 1, 3, 2)
