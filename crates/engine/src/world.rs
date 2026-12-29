//! One world: food, creatures and the tick.
//!
//! Layout is structure-of-arrays. Dead creatures keep their slot (slot i is
//! creature i for the whole generation) and are simply left out of `live`,
//! the list the tick walks. Nothing is allocated inside the tick.

use crate::body::{decode_action, Body, ACT, NO_FOOD};
use crate::brain::Brain;
use crate::config::{micro, Config, MICRO};
use crate::key::{tag, Key};

pub const ALIVE: u32 = u32::MAX;
/// In `World::home`: a creature with no parent, which starts its life anywhere.
pub const NO_SIDE: u8 = u8::MAX;

/// The energy books for one tick, in micro-units.
/// The invariant is `gained == spent + (stored_after - stored_before)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    pub gained: i64,
    pub spent: i64,
    pub stored_before: i64,
    pub stored_after: i64,
    // What `spent` is made of. `unpaid` is cost a dying creature could not cover.
    pub basal: i64,
    pub movement: i64,
    pub brain: i64,
    pub bad_food: i64,
    pub unpaid: i64,
    /// Energy that left the world with a creature that died of age or was
    /// caught, and energy that arrived with newcomers. Both are zero in
    /// generational mode.
    pub lost: i64,
    pub arrived: i64,
    /// The part of `gained` that predators took from catches. Zero unless
    /// predators live in the world.
    pub caught_energy: i64,
}

impl Ledger {
    pub fn balanced(&self) -> bool {
        self.gained + self.arrived == self.spent + self.lost + (self.stored_after - self.stored_before)
            && self.spent == self.basal + self.movement + self.brain + self.bad_food - self.unpaid
    }
}

#[derive(Clone)]
pub struct World {
    pub body: Body,
    pub tick: u32,
    pub lifetime: u32,
    pub early_ticks: u32,
    /// Good food type in the early and late part of life.
    pub good_early: u8,
    pub good_late: u8,
    key: Key,

    // Energy settings, micro-units.
    e_start: i64,
    e_basal: i64,
    e_move: f32,
    e_bite: i64,
    e_bad: i64,
    inv_e_ref: f32,
    inv_bite: f32,
    regrow: u32,
    bites: u8,
    food_count: usize,
    pub switch_every: u32,
    cue_reliability: f64,
    taste_decay: f32,
    /// Food regions: how many upright strips the world is cut into, and
    /// one over the width of a strip. With one region these are not used.
    pub regions: u8,
    inv_region_w: f32,
    /// With a heritable diet: the share of food type 0 each creature can
    /// digest, set when it is born. Empty without one.
    pub diet: Vec<f32>,
    /// With a diet over three or four food types: the share of every type
    /// each creature can digest, creature by creature, in the order of the
    /// types. Empty with two food types, where `diet` says it all.
    pub diet_shares: Vec<f32>,
    /// With a diet: whether the world's good food still counts
    /// (`world.good_with_diet`).
    diet_world: bool,
    /// An eaten item regrows in the region it was eaten in
    /// (`world.regrow_in_region`). Only with more than one region.
    regrow_in_region: bool,
    /// The barrier between regions (`world.barrier_leak`): whether there
    /// is one, the chance that a move across a boundary goes through, and
    /// the key its draws come from in this generation or epoch.
    barrier: bool,
    barrier_leak: f64,
    barrier_key: Key,
    /// Whether moves from one region into another are counted.
    count_crossings: bool,
    /// Moves that took a creature into another region, and moves the
    /// barrier held back, since the generation or epoch began. Measures
    /// only, like `arrivals`.
    pub crossings: u64,
    pub held: u64,
    /// With a barrier in a run with generations: the region each slot's
    /// creature starts its life in, which is its parent's. `NO_SIDE` is a
    /// creature with no parent, which starts anywhere. Empty otherwise.
    pub home: Vec<u8>,
    /// For test lives: grow food of this type only. None is the usual mix.
    only_food: Option<u8>,
    /// A memory world (`world.food_shown_ticks`, `world.food_hidden_ticks`):
    /// how long all food is shown and how long it is hidden, in turns. No
    /// food is ever hidden when `food_hidden` is 0.
    food_shown: u32,
    food_hidden: u32,
    /// A detour world (`world.walls`): the walls of this generation or
    /// epoch, each as the middle of the segment and 1.0 for upright or 0.0
    /// for level, half their length, how many a life has, and the moves
    /// they held back since the generation or epoch began.
    pub walls: Vec<[f32; 3]>,
    wall_half: f32,
    wall_count: usize,
    pub bumps: u64,
    /// A homing world (`world.nest_radius`): the radius squared, or 0 for
    /// a world where a bite pays at once, the place each creature was
    /// born or started its life, the energy it holds from bites and has
    /// not brought back, and the energy bitten, brought back and lost with
    /// its holder since the generation or epoch began.
    nest_r2: f32,
    pub nest_x: Vec<f32>,
    pub nest_y: Vec<f32>,
    pub carry: Vec<i64>,
    pub bitten: i64,
    pub banked: i64,
    /// A memory world with `world.held_ticks`: no creature turns or moves
    /// for this many ticks from the start of every turn of the food.
    still_ticks: u32,
    /// A detour world of pockets (`world.pockets`): walls for each food
    /// item (3 or 4), whether pockets are pinwheels, the hand of this
    /// generation or epoch, the ground a pocket takes, and how many food
    /// items have a place of this generation yet.
    pocket_walls: usize,
    pocket_hand: bool,
    pub hand: f32,
    pocket_span: f32,
    placed: usize,
    /// A homing world with `world.nest_sites`: the nests, laid out when
    /// the world is reset, and the square of `world.nest_clear`.
    pub sites: Vec<[f32; 2]>,
    site_count: usize,
    clear2: f32,
    /// The energy of the bites taken within the nest radius, in the
    /// generation or epoch. It is part of `bitten`.
    pub bitten_near: i64,
    /// In a memory world: the bites taken while food was hidden, in the
    /// generation or epoch. `eaten` holds all bites.
    pub hidden_bites: u64,
    pub carry_lost: i64,
    /// Energy lost to bad bites since the generation or epoch began. A
    /// measure only, like `total_gained`.
    pub total_bad: i64,
    /// Energy predators gained from catches since the generation or epoch
    /// began. A measure only.
    pub total_caught_energy: i64,

    // Creatures.
    pub n: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub hx: Vec<f32>,
    pub hy: Vec<f32>,
    pub energy: Vec<i64>,
    pub delta: Vec<i64>,
    pub taste: Vec<f32>,
    pub damage: Vec<f32>,
    /// Tick of death, or `ALIVE`.
    pub death_tick: Vec<u32>,
    /// Times a creature came within reach of a food item it was not at on
    /// the tick before: [items that pay well, items that pay badly].
    /// A measure only. It is not part of the state, a checkpoint or a digest.
    pub arrivals: [u64; 2],
    /// The same arrivals split by the item's cue, not by what it pays:
    /// [items whose cue is the good type now, the others]. Equal to
    /// `arrivals` when cues never lie. A measure only, like `arrivals`.
    pub cue_arrivals: [u64; 2],
    /// Every bite of the life, [good, bad]. `good_bites` and `bad_bites`
    /// start again when a slot is given to a newborn, and this does not.
    /// A measure only, like `arrivals`.
    pub eaten: [u64; 2],
    last_touch: Vec<u32>,
    pub good_bites: Vec<u32>,
    pub bad_bites: Vec<u32>,
    pub brain_cost: Vec<i64>,
    pub live: Vec<u32>,
    pub obs: Vec<f32>,
    pub act: Vec<f32>,
    pub touch: Vec<u32>,

    // Food.
    pub fx: Vec<f32>,
    pub fy: Vec<f32>,
    pub ftype: Vec<u8>,
    /// Bites left. 0 means used up and waiting to regrow.
    pub famount: Vec<u8>,
    pub fregrow: Vec<u32>,
    frespawns: Vec<u32>,

    // Food grid, rebuilt when food changes. Items are stored sorted by cell.
    ncx: usize,
    ncy: usize,
    inv_cw: f32,
    inv_ch: f32,
    cell_start: Vec<u32>,
    cursor: Vec<u32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
    gt: Vec<u8>,
    gid: Vec<u32>,
    dirty: bool,

    pub ledger: Ledger,
    pub total_gained: i64,
    pub total_spent: i64,

    // Predators: position and heading of each, and ticks left to rest.
    pub pred: Vec<[f32; 4]>,
    pub pred_rest: Vec<u32>,
    pred_cfg: crate::config::PredatorCfg,
    /// Creatures caught since the generation or epoch began.
    pub caught: u32,
    /// Catches of each predator, and, when predators have brains, what
    /// each wants to do this tick: turn and thrust.
    pub pred_caught: Vec<u32>,
    pub pred_act: Vec<[f32; 2]>,
    pub pred_external: bool,
    /// Predators that live in the world (`predators.living`). Each slot
    /// then has energy and can be empty. Otherwise every slot is alive for
    /// good and the energy arrays stay at zero.
    pub pred_living: bool,
    pub pred_alive: Vec<bool>,
    pub pred_energy: Vec<i64>,
    pub pred_delta: Vec<i64>,
    pub pred_brain_cost: Vec<i64>,
    /// Whether each predator made a catch on the last tick.
    pub pred_fed: Vec<bool>,
    pred_first: usize,
    e_pred_start: i64,
    e_pred_catch: i64,
    e_pred_basal: i64,
    e_pred_move: f32,
    inv_pred_catch: f32,
    // Creature grid, built each tick when creatures can see each other.
    social: bool,
    c_start: Vec<u32>,
    c_cursor: Vec<u32>,
    c_x: Vec<f32>,
    c_y: Vec<f32>,
    c_t: Vec<u8>,
    c_id: Vec<u32>,
}

/// The cell ranges of the grid to look through around cell (cx, cy): up to
/// two runs of cells in each of up to five rows.
fn nearby(ncx: isize, ncy: isize, cx: isize, cy: isize, out: &mut [(usize, usize); 10]) -> usize {
    let mut n = 0;
    let (r0, r1) = if ncy <= 5 { (0, ncy - 1) } else { (cy - 2, cy + 2) };
    for ry in r0..=r1 {
        let wrapped = if ry < 0 { ry + ncy } else if ry >= ncy { ry - ncy } else { ry };
        let row = (wrapped * ncx) as usize;
        let mut seg = |a: isize, b: isize| {
            out[n] = (row + a as usize, row + b as usize);
            n += 1;
        };
        if ncx <= 5 {
            seg(0, ncx);
        } else if cx < 2 {
            seg(cx - 2 + ncx, ncx);
            seg(0, cx + 3);
        } else if cx + 2 >= ncx {
            seg(cx - 2, ncx);
            seg(0, cx + 3 - ncx);
        } else {
            seg(cx - 2, cx + 3);
        }
    }
    n
}

impl World {
    pub fn new(cfg: &Config) -> World {
        let body = Body::new(cfg);
        let n = cfg.population;
        let f = cfg.world.food_count;
        let o = body.layout.len;
        let ncx = ((body.w / (body.reach * 0.5)) as usize).max(1);
        let ncy = ((body.h / (body.reach * 0.5)) as usize).max(1);
        World {
            tick: 0,
            lifetime: cfg.lifetime_ticks,
            early_ticks: (cfg.lifetime_ticks as f64 * cfg.world.early_fraction).round() as u32,
            good_early: 0,
            good_late: 0,
            key: Key(0),
            e_start: micro(cfg.energy.start),
            e_basal: micro(cfg.energy.basal_per_tick),
            e_move: (cfg.energy.move_per_tick * MICRO) as f32,
            e_bite: micro(cfg.world.bite_energy),
            e_bad: micro(cfg.world.bad_bite_energy),
            inv_e_ref: (1.0 / (2.0 * cfg.energy.start * MICRO)) as f32,
            inv_bite: (1.0 / (cfg.world.bite_energy * MICRO)) as f32,
            regrow: cfg.world.regrow_ticks,
            bites: cfg.world.food_bites.max(1),
            food_count: f,
            switch_every: cfg.world.switch_every,
            cue_reliability: cfg.world.cue_reliability,
            taste_decay: cfg.body.taste_decay,
            regions: cfg.world.regions as u8,
            inv_region_w: cfg.world.regions as f32 / cfg.world.size[0],
            diet: if cfg.genome.diet { vec![1.0 / cfg.world.food_types as f32; n] } else { Vec::new() },
            diet_shares: if cfg.genome.diet && cfg.world.food_types > 2 { vec![1.0 / cfg.world.food_types as f32; n * cfg.world.food_types] } else { Vec::new() },
            diet_world: cfg.genome.diet && cfg.world.good_with_diet,
            regrow_in_region: cfg.world.regrow_in_region && cfg.world.regions > 1,
            barrier: cfg.barrier(),
            barrier_leak: cfg.world.barrier_leak,
            barrier_key: Key(0),
            count_crossings: cfg.counts_crossings(),
            crossings: 0,
            held: 0,
            home: Vec::new(),
            only_food: None,
            food_shown: cfg.world.food_shown_ticks,
            food_hidden: cfg.world.food_hidden_ticks,
            walls: Vec::new(),
            wall_half: 0.5 * cfg.world.wall_length,
            wall_count: if cfg.world.pockets { cfg.world.food_count * if cfg.world.pocket_hand { 4 } else { 3 } } else { cfg.world.walls },
            still_ticks: cfg.world.held_ticks,
            pocket_walls: if !cfg.world.pockets { 0 } else if cfg.world.pocket_hand { 4 } else { 3 },
            pocket_hand: cfg.world.pocket_hand,
            hand: 1.0,
            pocket_span: cfg.pocket_span(),
            placed: 0,
            sites: Vec::new(),
            site_count: cfg.world.nest_sites,
            clear2: cfg.world.nest_clear * cfg.world.nest_clear,
            bumps: 0,
            nest_r2: cfg.world.nest_radius * cfg.world.nest_radius,
            nest_x: if cfg.world.nest_radius > 0.0 { vec![0.0; n] } else { Vec::new() },
            nest_y: if cfg.world.nest_radius > 0.0 { vec![0.0; n] } else { Vec::new() },
            carry: if cfg.world.nest_radius > 0.0 { vec![0; n] } else { Vec::new() },
            bitten: 0,
            banked: 0,
            bitten_near: 0,
            hidden_bites: 0,
            carry_lost: 0,
            total_caught_energy: 0,
            total_bad: 0,
            n,
            x: vec![0.0; n],
            y: vec![0.0; n],
            hx: vec![1.0; n],
            hy: vec![0.0; n],
            energy: vec![0; n],
            delta: vec![0; n],
            taste: vec![0.0; n],
            damage: vec![0.0; n],
            death_tick: vec![ALIVE; n],
            arrivals: [0; 2],
            cue_arrivals: [0; 2],
            eaten: [0; 2],
            last_touch: vec![NO_FOOD; n],
            good_bites: vec![0; n],
            bad_bites: vec![0; n],
            brain_cost: vec![0; n],
            live: Vec::with_capacity(n),
            obs: vec![0.0; n * o],
            act: vec![0.0; n * ACT],
            touch: vec![NO_FOOD; n],
            fx: vec![0.0; f],
            fy: vec![0.0; f],
            ftype: vec![0; f],
            famount: vec![0; f],
            fregrow: vec![0; f],
            frespawns: vec![0; f],
            ncx,
            ncy,
            inv_cw: ncx as f32 / body.w,
            inv_ch: ncy as f32 / body.h,
            cell_start: vec![0; ncx * ncy + 1],
            cursor: vec![0; ncx * ncy],
            gx: vec![0.0; f],
            gy: vec![0.0; f],
            gt: vec![0; f],
            gid: vec![0; f],
            dirty: true,
            ledger: Ledger::default(),
            total_gained: 0,
            total_spent: 0,
            pred: vec![[0.0, 0.0, 1.0, 0.0]; cfg.pred_slots()],
            pred_rest: vec![0; cfg.pred_slots()],
            pred_cfg: cfg.predators.clone(),
            caught: 0,
            pred_caught: vec![0; cfg.pred_slots()],
            pred_act: vec![[0.0; 2]; cfg.pred_slots()],
            pred_external: cfg.predators.evolved || cfg.predators.living.is_some(),
            pred_living: cfg.predators.living.is_some(),
            pred_alive: vec![true; cfg.pred_slots()],
            pred_energy: vec![0; cfg.pred_slots()],
            pred_delta: vec![0; cfg.pred_slots()],
            pred_brain_cost: vec![0; cfg.pred_slots()],
            pred_fed: vec![false; cfg.pred_slots()],
            pred_first: cfg.predators.count,
            e_pred_start: cfg.predators.living.as_ref().map_or(0, |l| micro(l.start_energy)),
            e_pred_catch: cfg.predators.living.as_ref().map_or(0, |l| micro(l.catch_energy)),
            e_pred_basal: cfg.predators.living.as_ref().map_or(0, |l| micro(l.basal_per_tick)),
            e_pred_move: cfg.predators.living.as_ref().map_or(0.0, |l| (l.move_per_tick * MICRO) as f32),
            inv_pred_catch: cfg.predators.living.as_ref().map_or(0.0, |l| (1.0 / (l.catch_energy.max(1e-9) * MICRO)) as f32),
            social: cfg.body.social_vision,
            c_start: vec![0; ncx * ncy + 1],
            c_cursor: vec![0; ncx * ncy],
            c_x: vec![0.0; n],
            c_y: vec![0.0; n],
            c_t: vec![0; n],
            c_id: vec![0; n],
            body,
        }
    }

    /// Start a generation: scatter creatures and food from `key`.
    pub fn reset(&mut self, key: Key, good_early: u8, good_late: u8) {
        self.key = key;
        self.tick = 0;
        self.good_early = good_early;
        self.good_late = good_late;
        self.barrier_key = key.derive(tag::BARRIER);
        self.crossings = 0;
        self.held = 0;
        self.lay_sites();
        let ck = key.derive(tag::CREATURE);
        for i in 0..self.n {
            let k = ck.derive(i as u64);
            self.x[i] = k.derive(0).f32() * self.body.w;
            // Behind a barrier a creature starts on its parent's side: the
            // same draw, laid across that region and not across the world.
            if let Some(&side) = self.home.get(i) {
                if side < self.regions {
                    self.x[i] = self.in_region(side, k.derive(0).f32());
                }
            }
            self.y[i] = k.derive(1).f32() * self.body.h;
            // With nests laid out, a creature starts its life at its own,
            // within one unit of the middle: the same two draws, laid
            // across a square of two units.
            if !self.sites.is_empty() {
                let site = self.sites[i % self.sites.len()];
                self.x[i] = (site[0] + 2.0 * k.derive(0).f32() - 1.0).rem_euclid(self.body.w);
                self.y[i] = (site[1] + 2.0 * k.derive(1).f32() - 1.0).rem_euclid(self.body.h);
            }
            let (s, c) = crate::detmath::sin_cos(k.derive(2).f64() * crate::detmath::TAU);
            self.hx[i] = c as f32;
            self.hy[i] = s as f32;
            self.energy[i] = self.e_start;
        }
        // A life starts at home with nothing held, and with new walls.
        if self.has_nest() {
            self.nest_x.clone_from(&self.x);
            self.nest_y.clone_from(&self.y);
            for i in 0..self.n.min(self.n * self.sites.len()) {
                let site = self.sites[i % self.sites.len()];
                (self.nest_x[i], self.nest_y[i]) = (site[0], site[1]);
            }
            self.carry.fill(0);
        }
        self.new_walls(key);
        (self.bitten, self.banked, self.carry_lost) = (0, 0, 0);
        (self.bitten_near, self.hidden_bites) = (0, 0);
        self.delta.fill(0);
        self.taste.fill(0.0);
        self.damage.fill(0.0);
        self.death_tick.fill(ALIVE);
        self.good_bites.fill(0);
        self.arrivals = [0; 2];
        self.cue_arrivals = [0; 2];
        self.eaten = [0; 2];
        self.last_touch.fill(NO_FOOD);
        self.bad_bites.fill(0);
        self.live.clear();
        self.live.extend(0..self.n as u32);
        self.truncate_food(self.food_count);
        self.frespawns.fill(0);
        for j in 0..self.fx.len() {
            self.ftype[j] = self.only_food.unwrap_or((j % self.body.types) as u8);
            // A pocket keeps clear of the items placed before it.
            self.placed = j;
            self.place_food(j);
        }
        self.placed = self.fx.len();
        if self.pocket_walls > 0 {
            self.walls.truncate(self.fx.len() * self.pocket_walls);
        }
        for p in 0..self.pred.len() {
            let k = key.derive(tag::PREDATOR).derive(p as u64);
            let (s, c) = crate::detmath::sin_cos(k.derive(2).f64() * crate::detmath::TAU);
            self.pred[p] = [k.derive(0).f32() * self.body.w, k.derive(1).f32() * self.body.h, c as f32, s as f32];
            self.pred_rest[p] = 0;
            if self.pred_living {
                // The first `count` slots hold the founders. The rest are empty.
                self.pred_alive[p] = p < self.pred_first;
                self.pred_energy[p] = if p < self.pred_first { self.e_pred_start } else { 0 };
                self.pred_delta[p] = 0;
                self.pred_fed[p] = false;
            }
        }
        self.caught = 0;
        self.pred_caught.fill(0);
        self.dirty = true;
        self.ledger = Ledger::default();
        self.ledger.stored_after = self.total_energy();
        self.total_gained = 0;
        self.total_spent = 0;
        self.total_bad = 0;
        self.total_caught_energy = 0;
    }

    fn truncate_food(&mut self, f: usize) {
        for v in [&mut self.fx, &mut self.fy] {
            v.truncate(f);
        }
        self.ftype.truncate(f);
        self.famount.truncate(f);
        self.fregrow.truncate(f);
        self.frespawns.truncate(f);
    }

    fn place_food(&mut self, j: usize) {
        let k = self.key.derive(tag::FOOD).derive(j as u64).derive(self.frespawns[j] as u64);
        self.fx[j] = k.derive(0).f32() * self.body.w;
        self.fy[j] = k.derive(1).f32() * self.body.h;
        if self.pocket_walls > 0 {
            // A pocket of its own, clear of the pockets of the other
            // items. A place too near one is drawn again, as below.
            let mut tries = 0u64;
            while tries < 32 && (0..self.fx.len()).any(|o| {
                let (dx, dy) = self.body.offset(self.fx[j], self.fy[j], self.fx[o], self.fy[o]);
                o != j && (self.placed == self.fx.len() || o < self.placed) && dx.abs() < self.pocket_span && dy.abs() < self.pocket_span
            }) {
                tries += 1;
                self.fx[j] = k.derive(2 * tries).f32() * self.body.w;
                self.fy[j] = k.derive(2 * tries + 1).f32() * self.body.h;
            }
            self.wall_in(j, (k.derive(u64::MAX).f32() * 4.0) as usize % 4);
        } else if self.clear2 > 0.0 {
            // No food within `nest_clear` of a nest. A place too near one
            // is drawn again, from draws of its own. The ground round the
            // nests is at most half the world, so 32 draws all but always
            // find a place, and the last one is kept whatever it is.
            let mut tries = 0u64;
            while tries < 32 && self.sites.iter().any(|s| {
                let (dx, dy) = self.body.offset(self.fx[j], self.fy[j], s[0], s[1]);
                dx * dx + dy * dy < self.clear2
            }) {
                tries += 1;
                self.fx[j] = k.derive(2 * tries).f32() * self.body.w;
                self.fy[j] = k.derive(2 * tries + 1).f32() * self.body.h;
            }
        }
        self.famount[j] = self.bites;
        self.frespawns[j] += 1;
    }

    /// Set the walls of the pocket round food item `j`: a square with
    /// its side `open` left out, or the four blades of a pinwheel of the
    /// hand of this generation or epoch.
    fn wall_in(&mut self, j: usize, open: usize) {
        let (per, h) = (self.pocket_walls, self.wall_half);
        // An item added by hand has walls from the first time it grows.
        // Until then the list is filled out with walls at its place.
        while self.walls.len() < (j + 1) * per {
            self.walls.push([self.fx[j], self.fy[j], 0.0]);
        }
        let mut at = j * per;
        for side in 0..4 {
            // The side stands across (nx, ny), out from the middle by
            // `out`, and is shifted along itself by `along`.
            let (nx, ny) = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][side];
            let (tx, ty) = (-ny * self.hand, nx * self.hand);
            let (out, along) = if self.pocket_hand { (1.25 * h, 0.5 * h) } else { (h, 0.0) };
            if self.pocket_hand || side != open {
                let (x, y) = (self.fx[j] + out * nx + along * tx, self.fy[j] + out * ny + along * ty);
                self.walls[at] = [x.rem_euclid(self.body.w), y.rem_euclid(self.body.h), if nx != 0.0 { 1.0 } else { 0.0 }];
                at += 1;
            }
        }
    }

    /// Lay out the nests of a homing world with `world.nest_sites`, from
    /// the key the world was reset with.
    fn lay_sites(&mut self) {
        let nk = self.key.derive(tag::NEST);
        self.sites = (0..self.site_count as u64).map(|s| [nk.derive(s).derive(0).f32() * self.body.w, nk.derive(s).derive(1).f32() * self.body.h]).collect();
    }

    /// A place across the world inside a region, from a draw in [0, 1)
    /// laid across the strip. If rounding at the edge of the strip would
    /// put it outside, it is the middle of the strip, so the region is
    /// always the one asked for.
    fn in_region(&self, region: u8, draw: f32) -> f32 {
        let strip = self.body.w / self.regions as f32;
        let x = (region as f32 + draw) * strip;
        if x < self.body.w && self.region_of(x) == region { x } else { (region as f32 + 0.5) * strip }
    }

    /// Regrow item `j` at a new place in the region it lies in, where it
    /// was eaten. The two draws are those of `place_food`, and the first
    /// one is laid across the strip and not across the world. If rounding
    /// at the edge of a strip would put the item outside it, the item
    /// goes to the middle of the strip, so the region never changes.
    fn regrow_food_in_place(&mut self, j: usize) {
        let region = self.region_of(self.fx[j]);
        let k = self.key.derive(tag::FOOD).derive(j as u64).derive(self.frespawns[j] as u64);
        self.fx[j] = self.in_region(region, k.derive(0).f32());
        self.fy[j] = k.derive(1).f32() * self.body.h;
        self.famount[j] = self.bites;
        self.frespawns[j] += 1;
    }

    /// Whether this food item pays the opposite of what its cue says. Drawn
    /// once for each time an item grows, so every bite of it agrees.
    pub fn miscued(&self, j: usize) -> bool {
        self.cue_reliability < 1.0 && self.key.derive(tag::FOOD).derive(j as u64).derive(self.frespawns[j] as u64).derive(2).f64() >= self.cue_reliability
    }

    /// Add a food item by hand (a viewer intervention). Returns its id.
    pub fn drop_food(&mut self, x: f32, y: f32, kind: u8) -> u32 {
        self.fx.push(x.rem_euclid(self.body.w));
        self.fy.push(y.rem_euclid(self.body.h));
        self.ftype.push(kind);
        self.famount.push(self.bites);
        self.fregrow.push(0);
        self.frespawns.push(1);
        let f = self.fx.len();
        self.gx.resize(f, 0.0);
        self.gy.resize(f, 0.0);
        self.gt.resize(f, 0);
        self.gid.resize(f, 0);
        self.dirty = true;
        f as u32 - 1
    }

    /// For probe arenas. Put food item `j` at a place, with a cue and a
    /// number of bites left. It never regrows. With no bites it is hidden.
    pub fn set_food(&mut self, j: usize, x: f32, y: f32, kind: u8, bites: u8) {
        self.fx[j] = x.rem_euclid(self.body.w);
        self.fy[j] = y.rem_euclid(self.body.h);
        self.ftype[j] = kind;
        self.famount[j] = bites;
        self.fregrow[j] = u32::MAX;
        self.dirty = true;
    }

    /// For probe arenas. Stand a creature at a place, alive, with a given
    /// energy and with no taste or pain left over. The energy books are not
    /// kept, so this is not for a world whose ledger is read.
    pub fn stand(&mut self, slot: usize, x: f32, y: f32, hx: f32, hy: f32, energy: i64) {
        if self.death_tick[slot] != ALIVE {
            self.death_tick[slot] = ALIVE;
            let at = self.live.partition_point(|&j| (j as usize) < slot);
            self.live.insert(at, slot as u32);
        }
        self.x[slot] = x.rem_euclid(self.body.w);
        self.y[slot] = y.rem_euclid(self.body.h);
        self.hx[slot] = hx;
        self.hy[slot] = hy;
        self.energy[slot] = energy;
        self.delta[slot] = 0;
        self.taste[slot] = 0.0;
        self.damage[slot] = 0.0;
        self.last_touch[slot] = NO_FOOD;
    }

    /// Set what a bad bite costs, in energy units. Used by a world whose
    /// bad food gets worse over the generations.
    pub fn set_bad_bite(&mut self, energy: f64) {
        self.e_bad = micro(energy);
    }

    /// Set the share of food items that pay what their cue says. Used by
    /// the home test to give a population a life where cues can lie. It
    /// changes no random stream, only which items are miscued.
    pub fn set_cue_reliability(&mut self, r: f64) {
        self.cue_reliability = r;
    }

    /// From the next `reset` on, grow food of one type only, or the usual
    /// mix of types with None. Used by `em niches` to ask which food a
    /// creature with a diet can live on. It changes no random stream.
    pub fn set_only_food(&mut self, kind: Option<u8>) {
        self.only_food = kind;
    }

    /// What a bad bite costs now, in micro-units.
    pub fn bad_bite(&self) -> i64 {
        self.e_bad
    }

    /// Whether a barrier stands between the regions of this world.
    pub fn has_barrier(&self) -> bool {
        self.barrier
    }

    /// Whether this world counts the moves from one region into another.
    pub fn counts_crossings(&self) -> bool {
        self.count_crossings
    }

    /// Give the barrier the key of the generation or epoch that begins. A
    /// world that starts with `reset` has it already. A continuing world
    /// gets it here, so that no epoch repeats the draws of another.
    pub fn set_barrier_key(&mut self, key: Key) {
        self.barrier_key = key.derive(tag::BARRIER);
    }

    pub fn good_now(&self) -> u8 {
        self.good_at(self.tick)
    }

    /// Whether all food is hidden from sight and smell at this tick, in a
    /// memory world. The clock is the tick of the generation or epoch.
    #[inline(always)]
    pub fn food_hidden_now(&self) -> bool {
        self.food_hidden > 0 && self.tick % (self.food_shown + self.food_hidden) >= self.food_shown
    }

    /// Whether this is a homing world, where a bite pays only at home.
    #[inline(always)]
    pub fn has_nest(&self) -> bool {
        self.nest_r2 > 0.0
    }

    /// Lay out the walls of the generation or epoch that begins, from its
    /// key: where the middle of each is, and whether it stands upright or
    /// lies level. Does nothing in a world without walls.
    pub fn new_walls(&mut self, key: Key) {
        self.bumps = 0;
        if self.wall_count == 0 {
            return;
        }
        let wk = key.derive(tag::WALL);
        self.walls.clear();
        if self.pocket_walls > 0 {
            // One hand for every pocket of this generation or epoch, and
            // a new open side for every pocket that stands.
            self.hand = if wk.derive(u64::MAX).f32() < 0.5 { 1.0 } else { -1.0 };
            for j in 0..self.fx.len() {
                self.wall_in(j, (wk.derive(j as u64).f32() * 4.0) as usize % 4);
            }
            return;
        }
        for w in 0..self.wall_count as u64 {
            let k = wk.derive(w);
            self.walls.push([k.derive(0).f32() * self.body.w, k.derive(1).f32() * self.body.h, if k.derive(2).f32() < 0.5 { 1.0 } else { 0.0 }]);
        }
    }

    /// Whether a step from a place would cross a wall.
    #[inline(always)]
    fn crosses_wall(&self, x: f32, y: f32, dx: f32, dy: f32) -> bool {
        for w in &self.walls {
            // The creature as the wall sees it, by the short way round.
            let (ox, oy) = self.body.offset(w[0], w[1], x, y);
            let (a, along, da, dalong) = if w[2] != 0.0 { (ox, oy, dx, dy) } else { (oy, ox, dy, dx) };
            let b = a + da;
            if (a < 0.0) != (b < 0.0) {
                // Where the step crosses the wall's line.
                let c = along + dalong * (a / (a - b));
                if c >= -self.wall_half && c <= self.wall_half {
                    return true;
                }
            }
        }
        false
    }

    /// The region a place lies in: the strip of the world its x falls in.
    /// Always 0 in a world with one region.
    #[inline(always)]
    pub fn region_of(&self, x: f32) -> u8 {
        if self.regions <= 1 {
            0
        } else {
            ((x * self.inv_region_w) as u8).min(self.regions - 1)
        }
    }

    /// The good food type in a region, when `good` is the scheduled good
    /// type. The first region has the scheduled type and each further
    /// region the next one, so with two regions and two types the halves
    /// of the world pay for opposite cues.
    #[inline(always)]
    pub fn good_in(&self, good: u8, region: u8) -> u8 {
        if self.regions <= 1 {
            good
        } else {
            ((good as u32 + region as u32) % self.body.types as u32) as u8
        }
    }

    /// Whether this world pays a bite by the diet of the creature that
    /// eats it and not by a good food type of its own.
    #[inline(always)]
    pub fn has_diet(&self) -> bool {
        !self.diet.is_empty()
    }

    /// Whether the world's good food still counts beside the diets
    /// (`world.good_with_diet`).
    pub fn diet_in_world(&self) -> bool {
        self.diet_world
    }

    /// What food there is now that pays, and all of it, in bites. An eater
    /// that takes whatever it comes to gets good bites in about this share.
    /// None where the good food is not the same for everyone, because each
    /// creature has a diet of its own.
    pub fn good_left(&self) -> Option<(u64, u64)> {
        if self.has_diet() {
            return None;
        }
        let good = self.good_now();
        let mut left = (0, 0);
        for j in (0..self.fx.len()).filter(|&j| self.famount[j] > 0) {
            let bites = self.famount[j] as u64;
            left.1 += bites;
            if (self.ftype[j] == self.good_for(good, j)) != self.miscued(j) {
                left.0 += bites;
            }
        }
        Some(left)
    }

    /// Give the creature in a slot its diet, from the diet genes at the
    /// end of its genome. Call when it is born. Does nothing in a world
    /// without diets.
    pub fn set_diet(&mut self, slot: usize, genome: &[f32]) {
        if self.diet.is_empty() {
            return;
        }
        if self.diet_shares.is_empty() {
            self.diet[slot] = crate::brain::diet::share(genome[genome.len() - 1]);
        } else {
            let k = self.body.types;
            let out = &mut self.diet_shares[slot * k..(slot + 1) * k];
            crate::brain::diet::shares(&genome[genome.len() - k..], out);
            self.diet[slot] = out[0];
        }
    }

    /// The share of a food type the creature in a slot can digest.
    #[inline(always)]
    pub fn diet_share(&self, slot: usize, kind: usize) -> f32 {
        if self.diet_shares.is_empty() {
            if kind == 0 { self.diet[slot] } else { 1.0 - self.diet[slot] }
        } else {
            self.diet_shares[slot * self.body.types + kind]
        }
    }

    /// What one bite of a food type gives a creature and costs it, in
    /// micro-units, by its diet: the bite energy times the share of that
    /// type it can digest, and the bad bite energy times the rest.
    #[inline(always)]
    pub fn diet_pay(&self, slot: usize, kind: u8) -> (i64, i64) {
        let s = if self.diet_shares.is_empty() {
            let s0 = self.diet[slot] as f64;
            if kind == 0 { s0 } else { 1.0 - s0 }
        } else {
            self.diet_shares[slot * self.body.types + kind as usize] as f64
        };
        ((self.e_bite as f64 * s).round() as i64, (self.e_bad as f64 * (1.0 - s)).round() as i64)
    }

    /// What one bite of food item `f` gives the creature in `slot` and
    /// costs it, in a world with diets. Where the world's good food counts
    /// as well, an item that is not food here and now is a bad bite for
    /// everyone, with no gain and the whole cost.
    #[inline(always)]
    fn diet_bite(&self, slot: usize, f: usize, good: u8) -> (i64, i64) {
        if self.diet_world && (self.ftype[f] == self.good_for(good, f)) == self.miscued(f) {
            (0, self.e_bad)
        } else {
            self.diet_pay(slot, self.ftype[f])
        }
    }

    /// The good food type where food item `f` lies, given the scheduled one.
    #[inline(always)]
    fn good_for(&self, good: u8, f: usize) -> u8 {
        self.good_in(good, self.region_of(self.fx[f]))
    }

    // ---- births and deaths inside the world (ecological mode, predators) ----

    /// Remove a living creature. The energy it held leaves the world and is
    /// booked as lost. Call between ticks.
    pub fn kill(&mut self, i: usize) {
        if self.death_tick[i] != ALIVE {
            return;
        }
        // What it held from bites and had not brought home goes with it.
        if let Some(c) = self.carry.get_mut(i) {
            self.carry_lost += std::mem::take(c);
        }
        let e = std::mem::take(&mut self.energy[i]);
        self.ledger.lost += e;
        self.ledger.stored_after -= e;
        self.death_tick[i] = self.tick.saturating_sub(1);
        self.live.retain(|&j| j as usize != i);
    }

    /// Put a creature into a free slot. `arrived` says whether its energy is
    /// new to the world (a newcomer) or was handed over by a parent.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(&mut self, slot: usize, x: f32, y: f32, hx: f32, hy: f32, energy: i64, arrived: bool) {
        debug_assert!(self.death_tick[slot] != ALIVE);
        self.x[slot] = x.rem_euclid(self.body.w);
        self.y[slot] = y.rem_euclid(self.body.h);
        self.hx[slot] = hx;
        self.hy[slot] = hy;
        self.energy[slot] = energy;
        self.delta[slot] = 0;
        self.taste[slot] = 0.0;
        self.damage[slot] = 0.0;
        self.death_tick[slot] = ALIVE;
        self.good_bites[slot] = 0;
        self.bad_bites[slot] = 0;
        // Its home is where it is born or arrives.
        if self.has_nest() {
            self.nest_x[slot] = self.x[slot];
            self.nest_y[slot] = self.y[slot];
            // With nests laid out its home is the nest nearest to there.
            let mut near = f32::MAX;
            for s in &self.sites {
                let (dx, dy) = self.body.offset(self.x[slot], self.y[slot], s[0], s[1]);
                if dx * dx + dy * dy < near {
                    near = dx * dx + dy * dy;
                    (self.nest_x[slot], self.nest_y[slot]) = (s[0], s[1]);
                }
            }
            self.carry[slot] = 0;
        }
        if arrived {
            self.ledger.arrived += energy;
            self.ledger.stored_after += energy;
        }
        // `live` stays in slot order, which is the order creatures eat in.
        let at = self.live.partition_point(|&j| (j as usize) < slot);
        self.live.insert(at, slot as u32);
    }

    /// The lowest free slot, if any.
    pub fn free_slot(&self) -> Option<usize> {
        self.death_tick.iter().position(|&d| d != ALIVE)
    }

    /// Start a new epoch of a continuing world: the clock goes back to 0
    /// and the food timers move with it.
    pub fn new_epoch(&mut self, good_early: u8, good_late: u8) {
        for f in &mut self.fregrow {
            *f = f.saturating_sub(self.tick);
        }
        for d in &mut self.death_tick {
            if *d != ALIVE {
                *d = 0;
            }
        }
        self.tick = 0;
        self.good_early = good_early;
        self.good_late = good_late;
        self.good_bites.fill(0);
        self.arrivals = [0; 2];
        self.cue_arrivals = [0; 2];
        self.eaten = [0; 2];
        self.crossings = 0;
        self.held = 0;
        (self.bitten, self.banked, self.carry_lost) = (0, 0, 0);
        (self.bitten_near, self.hidden_bites) = (0, 0);
        self.last_touch.fill(NO_FOOD);
        self.bad_bites.fill(0);
        self.total_gained = 0;
        self.total_spent = 0;
        self.total_bad = 0;
        self.total_caught_energy = 0;
        self.caught = 0;
        self.pred_caught.fill(0);
    }

    /// Everything needed to carry a world on later, as bytes.
    pub fn save(&self, o: &mut crate::store::Out) {
        o.u32(self.tick);
        o.u8(self.good_early);
        o.u8(self.good_late);
        o.u64(self.key.0);
        for v in [&self.x, &self.y, &self.hx, &self.hy, &self.taste, &self.damage, &self.fx, &self.fy] {
            o.f32s(v);
        }
        for v in [&self.energy, &self.delta, &self.brain_cost] {
            o.u64s(&v.iter().map(|&e| e as u64).collect::<Vec<_>>());
        }
        for v in [&self.death_tick, &self.good_bites, &self.bad_bites, &self.live, &self.fregrow, &self.frespawns] {
            o.u32s(v);
        }
        o.bytes(&self.ftype);
        o.bytes(&self.famount);
        o.u64(self.ledger.stored_after as u64);
        o.f32s(&self.pred.iter().flatten().copied().collect::<Vec<_>>());
        o.u32s(&self.pred_rest);
        // Only a world whose predators live in it has more to keep, so
        // every other saved world is the bytes it always was.
        if self.pred_living {
            o.bytes(&self.pred_alive.iter().map(|&a| a as u8).collect::<Vec<u8>>());
            o.bytes(&self.pred_fed.iter().map(|&a| a as u8).collect::<Vec<u8>>());
            for v in [&self.pred_energy, &self.pred_delta, &self.pred_brain_cost] {
                o.u64s(&v.iter().map(|&e| e as u64).collect::<Vec<_>>());
            }
        }
        // The same for a world with walls and for one with nests.
        if self.wall_count > 0 {
            o.f32s(&self.walls.iter().flatten().copied().collect::<Vec<_>>());
        }
        if self.pocket_walls > 0 {
            o.f32s(&[self.hand]);
        }
        if self.has_nest() {
            o.f32s(&self.nest_x);
            o.f32s(&self.nest_y);
            o.u64s(&self.carry.iter().map(|&e| e as u64).collect::<Vec<_>>());
        }
    }

    pub fn load(&mut self, i: &mut crate::store::In) -> crate::store::Res<()> {
        self.tick = i.u32()?;
        self.good_early = i.u8()?;
        self.good_late = i.u8()?;
        self.key = Key(i.u64()?);
        for v in [&mut self.x, &mut self.y, &mut self.hx, &mut self.hy, &mut self.taste, &mut self.damage, &mut self.fx, &mut self.fy] {
            *v = i.f32s()?;
        }
        for v in [&mut self.energy, &mut self.delta, &mut self.brain_cost] {
            *v = i.u64s()?.into_iter().map(|e| e as i64).collect();
        }
        for v in [&mut self.death_tick, &mut self.good_bites, &mut self.bad_bites, &mut self.live, &mut self.fregrow, &mut self.frespawns] {
            *v = i.u32s()?;
        }
        self.ftype = i.bytes()?.to_vec();
        self.famount = i.bytes()?.to_vec();
        self.ledger = Ledger { stored_after: i.u64()? as i64, ..Ledger::default() };
        self.pred = i.f32s()?.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        self.pred_rest = i.u32s()?;
        if self.pred_living {
            self.pred_alive = i.bytes()?.iter().map(|&b| b != 0).collect();
            self.pred_fed = i.bytes()?.iter().map(|&b| b != 0).collect();
            for v in [&mut self.pred_energy, &mut self.pred_delta, &mut self.pred_brain_cost] {
                *v = i.u64s()?.into_iter().map(|e| e as i64).collect();
            }
            if self.pred_alive.len() != self.pred.len() || self.pred_energy.len() != self.pred.len() {
                return Err("saved predators do not fit this config".into());
            }
        }
        if self.wall_count > 0 {
            self.walls = i.f32s()?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        }
        if self.pocket_walls > 0 {
            self.hand = i.f32s()?.first().copied().unwrap_or(1.0);
        }
        if self.has_nest() {
            self.nest_x = i.f32s()?;
            self.nest_y = i.f32s()?;
            self.carry = i.u64s()?.into_iter().map(|e| e as i64).collect();
            if self.nest_x.len() != self.n || self.nest_y.len() != self.n || self.carry.len() != self.n {
                return Err("saved nests do not fit this config".into());
            }
        }
        // The nests come from the key the world was reset with, which is
        // saved, so they are laid out again and not stored.
        self.lay_sites();
        self.placed = self.fx.len();
        self.total_gained = 0;
        self.total_spent = 0;
        self.total_bad = 0;
        self.total_caught_energy = 0;
        self.dirty = true;
        if self.x.len() != self.n || self.fx.len() != self.food_count {
            return Err("saved world does not fit this config".into());
        }
        Ok(())
    }

    /// The good food type at a tick of this generation.
    pub fn good_at(&self, tick: u32) -> u8 {
        let base = if tick < self.early_ticks { self.good_early } else { self.good_late };
        if self.switch_every == 0 {
            base
        } else {
            ((base as u32 + tick / self.switch_every) % self.body.types as u32) as u8
        }
    }

    /// How clumped the living creatures are: the mean number of others
    /// within 2 units of each. The measure of swarming.
    pub fn neighbours(&self) -> f64 {
        let mut pairs = 0u64;
        for (k, &a) in self.live.iter().enumerate() {
            for &b in &self.live[k + 1..] {
                let (dx, dy) = self.body.offset(self.x[a as usize], self.y[a as usize], self.x[b as usize], self.y[b as usize]);
                pairs += (dx * dx + dy * dy < 4.0) as u64;
            }
        }
        if self.live.is_empty() { 0.0 } else { 2.0 * pairs as f64 / self.live.len() as f64 }
    }

    /// All the energy stored in the world: in the creatures, and in the
    /// predators where they live in it.
    pub fn total_energy(&self) -> i64 {
        self.energy.iter().sum::<i64>() + self.pred_energy.iter().sum::<i64>()
    }

    // ---- predators that live in the world ----

    pub fn pred_alive_count(&self) -> usize {
        if self.pred_living { self.pred_alive.iter().filter(|&&a| a).count() } else { self.pred.len() }
    }

    /// The lowest empty predator slot, if any.
    pub fn pred_free_slot(&self) -> Option<usize> {
        self.pred_alive.iter().position(|&a| !a)
    }

    /// Remove a living predator. The energy it held leaves the world and
    /// is booked as lost. Call between ticks.
    pub fn pred_kill(&mut self, p: usize) {
        if !self.pred_alive[p] {
            return;
        }
        let e = std::mem::take(&mut self.pred_energy[p]);
        self.ledger.lost += e;
        self.ledger.stored_after -= e;
        self.pred_alive[p] = false;
    }

    /// Put a predator into an empty slot. `arrived` says whether its
    /// energy is new to the world (a newcomer) or was handed over by a parent.
    #[allow(clippy::too_many_arguments)]
    pub fn pred_spawn(&mut self, p: usize, x: f32, y: f32, hx: f32, hy: f32, energy: i64, arrived: bool) {
        debug_assert!(!self.pred_alive[p]);
        self.pred[p] = [x.rem_euclid(self.body.w), y.rem_euclid(self.body.h), hx, hy];
        self.pred_rest[p] = 0;
        self.pred_alive[p] = true;
        self.pred_energy[p] = energy;
        self.pred_delta[p] = 0;
        self.pred_fed[p] = false;
        self.pred_caught[p] = 0;
        if arrived {
            self.ledger.arrived += energy;
            self.ledger.stored_after += energy;
        }
    }

    /// What a predator pays on a tick and how its energy stands after,
    /// booked in `l`. `gain` is what a catch gave it on this tick. A
    /// predator that reaches zero dies. Returns the change in its energy.
    fn pred_settle(&mut self, p: usize, thrust: f32, gain: i64, l: &mut Ledger) -> i64 {
        let movement = (thrust * self.e_pred_move) as i64;
        let cost = self.e_pred_basal + movement + self.pred_brain_cost[p];
        let before = self.pred_energy[p];
        let have = before + gain;
        let paid = cost.min(have);
        let after = have - paid;
        self.pred_energy[p] = after;
        self.pred_delta[p] = after - before;
        self.pred_fed[p] = gain > 0;
        l.gained += gain;
        l.caught_energy += gain;
        l.spent += paid;
        l.basal += self.e_pred_basal;
        l.movement += movement;
        l.brain += self.pred_brain_cost[p];
        l.unpaid += cost - paid;
        if after == 0 {
            self.pred_alive[p] = false;
        }
        after - before
    }

    pub fn alive(&self, i: usize) -> bool {
        self.death_tick[i] == ALIVE
    }

    /// Ask the brain what each creature costs to run. Call after `develop`.
    pub fn charge_brains(&mut self, brain: &dyn Brain, states: &[f32], per_neuron: i64, per_synapse: i64) {
        let s = brain.layout().state_len;
        if per_neuron == 0 && per_synapse == 0 {
            self.brain_cost.fill(0);
            return;
        }
        for i in 0..self.n {
            self.brain_cost[i] = brain.cost(&states[i * s..(i + 1) * s], per_neuron, per_synapse);
        }
    }

    fn rebuild_grid(&mut self) {
        self.cell_start.fill(0);
        let f = self.fx.len();
        for j in 0..f {
            if self.famount[j] > 0 {
                let c = self.cell_of(self.fx[j], self.fy[j]);
                self.cell_start[c + 1] += 1;
            }
        }
        for c in 0..self.ncx * self.ncy {
            self.cell_start[c + 1] += self.cell_start[c];
            self.cursor[c] = self.cell_start[c];
        }
        for j in 0..f {
            if self.famount[j] > 0 {
                let c = self.cell_of(self.fx[j], self.fy[j]);
                let at = self.cursor[c] as usize;
                self.cursor[c] += 1;
                self.gx[at] = self.fx[j];
                self.gy[at] = self.fy[j];
                self.gt[at] = self.ftype[j];
                self.gid[at] = j as u32;
            }
        }
        self.dirty = false;
    }

    #[inline(always)]
    fn cell_of(&self, x: f32, y: f32) -> usize {
        let cx = ((x * self.inv_cw) as usize).min(self.ncx - 1);
        let cy = ((y * self.inv_ch) as usize).min(self.ncy - 1);
        cy * self.ncx + cx
    }

    /// Step 1 of the tick. Fills `obs` and `touch` for every live creature.
    pub fn sense(&mut self) {
        if self.dirty {
            self.rebuild_grid();
        }
        let o_n = self.body.layout.len;
        let inside = self.body.layout.inside;
        let (ncx, ncy) = (self.ncx as isize, self.ncy as isize);
        if self.social {
            // Living creatures, sorted into the same grid cells as food.
            self.c_start.fill(0);
            for &i in &self.live {
                let c = self.cell_of(self.x[i as usize], self.y[i as usize]);
                self.c_start[c + 1] += 1;
            }
            for c in 0..self.ncx * self.ncy {
                self.c_start[c + 1] += self.c_start[c];
                self.c_cursor[c] = self.c_start[c];
            }
            for &i in &self.live {
                let c = self.cell_of(self.x[i as usize], self.y[i as usize]);
                let at = self.c_cursor[c] as usize;
                self.c_cursor[c] += 1;
                self.c_x[at] = self.x[i as usize];
                self.c_y[at] = self.y[i as usize];
                self.c_id[at] = i;
            }
        }
        let hidden = self.food_hidden_now();
        let body = &self.body;
        let mut s = body.sense();
        let mut s2 = body.sense();
        let mut cells = [(0usize, 0usize); 10];
        // Empty predator slots cannot be seen. Without predators that live
        // in the world every slot is alive, so this is every predator.
        let (pred_x, pred_y): (Vec<f32>, Vec<f32>) = self.pred.iter().zip(&self.pred_alive).filter(|(_, &a)| a).map(|(p, _)| (p[0], p[1])).unzip();
        let pred_t = vec![1u8; pred_x.len()];
        let pred_id = vec![0u32; pred_x.len()];
        for &i in &self.live {
            let i = i as usize;
            let (x, y, hx, hy) = (self.x[i], self.y[i], self.hx[i], self.hy[i]);
            body.begin(&mut s);
            let cx = ((x * self.inv_cw) as isize).min(ncx - 1);
            let cy = ((y * self.inv_ch) as isize).min(ncy - 1);
            let (r0, r1) = if ncy <= 5 { (0, ncy - 1) } else { (cy - 2, cy + 2) };
            for ry in r0..=r1 {
                let wrapped = if ry < 0 { ry + ncy } else if ry >= ncy { ry - ncy } else { ry };
                let row = (wrapped * ncx) as usize;
                let mut seg = |a: usize, b: usize| {
                    let lo = self.cell_start[row + a] as usize;
                    let hi = self.cell_start[row + b] as usize;
                    if hi > lo {
                        body.scan(x, y, hx, hy, &self.gx[lo..hi], &self.gy[lo..hi], &self.gt[lo..hi], &self.gid[lo..hi], &mut s);
                    }
                };
                if ncx <= 5 {
                    seg(0, ncx as usize);
                } else if cx < 2 {
                    seg((cx - 2 + ncx) as usize, ncx as usize);
                    seg(0, (cx + 3) as usize);
                } else if cx + 2 >= ncx {
                    seg((cx - 2) as usize, ncx as usize);
                    seg(0, (cx + 3 - ncx) as usize);
                } else {
                    seg((cx - 2) as usize, (cx + 3) as usize);
                }
            }
            let row = &mut self.obs[i * o_n..(i + 1) * o_n];
            body.finish(&mut s, row);
            if hidden {
                // Food is hidden from sight and smell but is still there:
                // the creature senses an empty world and keeps its touch.
                let touch = s.touch;
                body.begin(&mut s);
                body.finish(&mut s, row);
                s.touch = touch;
            }
            row[inside] = (self.energy[i] as f32 * self.inv_e_ref).min(2.0);
            row[inside + 1] = (self.delta[i] as f32 * self.inv_bite).clamp(-2.0, 2.0);
            row[inside + 2] = self.taste[i];
            row[inside + 3] = self.damage[i];
            if let Some(others) = body.layout.others {
                // Other creatures are kind 0 and predators kind 1. A creature
                // never sees itself: it is at distance zero, behind no ray.
                body.begin(&mut s2);
                let n = nearby(ncx, ncy, cx, cy, &mut cells);
                for &(a, b) in &cells[..n] {
                    let (lo, hi) = (self.c_start[a] as usize, self.c_start[b] as usize);
                    if hi > lo {
                        body.scan(x, y, hx, hy, &self.c_x[lo..hi], &self.c_y[lo..hi], &self.c_t[lo..hi], &self.c_id[lo..hi], &mut s2);
                    }
                }
                body.scan(x, y, hx, hy, &pred_x, &pred_y, &pred_t, &pred_id, &mut s2);
                let rays = body.rays;
                let (a, b) = row[others..].split_at_mut(rays);
                body.nearness(&mut s2, 0, a);
                body.nearness(&mut s2, 1, &mut b[..rays]);
            }
            self.touch[i] = s.touch;
        }
    }

    /// What each predator senses, in the same layout as a creature's
    /// observation: prey on the "others" rays, fellow predators on the
    /// "predator" rays. Call after `sense`, which sorts the creatures.
    pub fn sense_predators(&self, obs: &mut [f32]) {
        let body = &self.body;
        let (Some(others), o_n) = (body.layout.others, body.layout.len) else { return };
        let (ncx, ncy) = (self.ncx as isize, self.ncy as isize);
        let mut s = body.sense();
        let mut cells = [(0usize, 0usize); 10];
        let (px, py): (Vec<f32>, Vec<f32>) = self.pred.iter().zip(&self.pred_alive).filter(|(_, &a)| a).map(|(p, _)| (p[0], p[1])).unzip();
        let (kind, id) = (vec![1u8; px.len()], vec![0u32; px.len()]);
        for (p, pr) in self.pred.iter().enumerate() {
            if !self.pred_alive[p] {
                continue;
            }
            let [x, y, hx, hy] = *pr;
            body.begin(&mut s);
            let cx = ((x * self.inv_cw) as isize).min(ncx - 1);
            let cy = ((y * self.inv_ch) as isize).min(ncy - 1);
            let n = nearby(ncx, ncy, cx, cy, &mut cells);
            for &(a, b) in &cells[..n] {
                let (lo, hi) = (self.c_start[a] as usize, self.c_start[b] as usize);
                if hi > lo {
                    body.scan(x, y, hx, hy, &self.c_x[lo..hi], &self.c_y[lo..hi], &self.c_t[lo..hi], &self.c_id[lo..hi], &mut s);
                }
            }
            body.scan(x, y, hx, hy, &px, &py, &kind, &id, &mut s);
            let row = &mut obs[p * o_n..(p + 1) * o_n];
            row.fill(0.0);
            row[body.layout.inside] = 1.0;
            row[body.layout.inside + 3] = (self.pred_rest[p] > 0) as u8 as f32;
            if self.pred_living {
                // A predator that lives in the world feels its own energy,
                // its change, and a catch as a taste.
                row[body.layout.inside] = (self.pred_energy[p] as f32 * self.inv_e_ref).min(2.0);
                row[body.layout.inside + 1] = (self.pred_delta[p] as f32 * self.inv_pred_catch).clamp(-2.0, 2.0);
                row[body.layout.inside + 2] = self.pred_fed[p] as u8 as f32;
            }
            let (a, b) = row[others..].split_at_mut(body.rays);
            body.nearness(&mut s, 0, a);
            body.nearness(&mut s, 1, &mut b[..body.rays]);
        }
    }

    /// Steps 3 to 5 of the tick: act, update the world, settle energy.
    pub fn act_and_settle(&mut self) {
        let good = self.good_now();
        let hidden = self.food_hidden_now();
        // In a memory world with `held_ticks`, no creature turns or moves
        // at the start of every turn of the food. It can still bite.
        let still = self.still_ticks > 0 && self.tick % (self.food_shown + self.food_hidden) < self.still_ticks;
        let stored_before = self.ledger.stored_after;
        let mut l = Ledger { stored_before, ..Ledger::default() };
        let mut stored = stored_before;
        let mut died = false;
        for &i in &self.live {
            let i = i as usize;
            let (turn, thrust, eat) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
            let thrust = if still { 0.0 } else { thrust };
            // Eat: one bite of the food sensed in reach this tick.
            let (mut gain, mut bad) = (0i64, 0i64);
            let f = self.touch[i];
            if f != NO_FOOD && f != self.last_touch[i] {
                if self.has_diet() {
                    // With a diet an item pays well when a bite of it gives
                    // this creature more than it costs.
                    let (g, b) = self.diet_bite(i, f as usize, good);
                    self.arrivals[(g <= b) as usize] += 1;
                    // By the cue an item shows: against the world's good
                    // food where that counts, and by the diet otherwise.
                    let by_cue = if self.diet_world { self.ftype[f as usize] != self.good_for(good, f as usize) } else { g <= b };
                    self.cue_arrivals[by_cue as usize] += 1;
                } else {
                    let here = self.good_for(good, f as usize);
                    let pays = (self.ftype[f as usize] == here) != self.miscued(f as usize);
                    self.arrivals[!pays as usize] += 1;
                    self.cue_arrivals[(self.ftype[f as usize] != here) as usize] += 1;
                }
            }
            self.last_touch[i] = f;
            if eat && f != NO_FOOD && self.famount[f as usize] > 0 {
                let f = f as usize;
                self.famount[f] -= 1;
                self.hidden_bites += hidden as u64;
                if self.has_diet() {
                    (gain, bad) = self.diet_bite(i, f, good);
                    if gain > bad {
                        self.good_bites[i] += 1;
                    } else {
                        self.bad_bites[i] += 1;
                    }
                    self.eaten[(gain <= bad) as usize] += 1;
                } else if (self.ftype[f] == self.good_for(good, f)) != self.miscued(f) {
                    gain = self.e_bite;
                    self.good_bites[i] += 1;
                    self.eaten[0] += 1;
                } else {
                    bad = self.e_bad;
                    self.bad_bites[i] += 1;
                    self.eaten[1] += 1;
                }
                if self.famount[f] == 0 {
                    self.fregrow[f] = self.tick + self.regrow;
                    self.dirty = true;
                }
            }
            // In a homing world the bite is held and not yet the creature's.
            let bite_gain = gain;
            if self.has_nest() {
                self.carry[i] += gain;
                self.bitten += gain;
                // Where the bite was taken, for the log. A bite at home is
                // one a creature that never leaves would also have.
                let (dx, dy) = self.body.offset(self.x[i], self.y[i], self.nest_x[i], self.nest_y[i]);
                if dx * dx + dy * dy <= self.nest_r2 {
                    self.bitten_near += gain;
                }
                gain = 0;
            }
            let (from, from_y) = (self.x[i], self.y[i]);
            if !still {
                self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
            }
            // A move into another region. Behind a barrier it goes through
            // with the chance of the leak. A creature that is held keeps
            // its place across the world and has still turned, moved along
            // the barrier and paid for the move.
            if self.count_crossings && self.region_of(from) != self.region_of(self.x[i]) {
                if !self.barrier || self.barrier_key.derive(i as u64).derive(self.tick as u64).f64() < self.barrier_leak {
                    self.crossings += 1;
                } else {
                    self.x[i] = from;
                    self.held += 1;
                }
            }
            // A move into a wall is held. The creature stays where it was,
            // has still turned and paid for the move, and feels a bump.
            let mut bumped = false;
            if !self.walls.is_empty() {
                let (dx, dy) = self.body.offset(from, from_y, self.x[i], self.y[i]);
                if self.crosses_wall(from, from_y, dx, dy) {
                    self.x[i] = from;
                    self.y[i] = from_y;
                    self.bumps += 1;
                    bumped = true;
                }
            }
            // At home, what the creature holds from its bites becomes its own.
            if self.has_nest() && self.carry[i] > 0 {
                let (dx, dy) = self.body.offset(self.x[i], self.y[i], self.nest_x[i], self.nest_y[i]);
                if dx * dx + dy * dy <= self.nest_r2 {
                    gain = std::mem::take(&mut self.carry[i]);
                    self.banked += gain;
                }
            }
            // Settle. A creature can only spend what it has.
            let movement = (thrust * self.e_move) as i64;
            let cost = self.e_basal + movement + self.brain_cost[i] + bad;
            let before = self.energy[i];
            let have = before + gain;
            let paid = cost.min(have);
            let after = have - paid;
            self.energy[i] = after;
            self.delta[i] = after - before;
            // With a diet a bite both gives and costs. It tastes good when
            // it gives more than it costs and hurts when it costs more.
            let (tasty, hurts) = if self.has_diet() { (bite_gain > bad, bad > bite_gain) } else { (bite_gain > 0, bad > 0) };
            self.taste[i] = if tasty { 1.0 } else { self.taste[i] * self.taste_decay };
            self.damage[i] = if hurts || bumped { 1.0 } else { self.damage[i] * self.taste_decay };
            l.gained += gain;
            l.spent += paid;
            l.basal += self.e_basal;
            l.movement += movement;
            l.brain += self.brain_cost[i];
            l.bad_food += bad;
            l.unpaid += cost - paid;
            stored += after - before;
            if after == 0 {
                self.death_tick[i] = self.tick;
                died = true;
            }
        }
        // Predators hunt.
        for p in 0..self.pred.len() {
            if !self.pred_alive[p] {
                continue;
            }
            if self.pred_rest[p] > 0 {
                self.pred_rest[p] -= 1;
                if self.pred_living {
                    stored += self.pred_settle(p, 0.0, 0, &mut l);
                }
                continue;
            }
            let [px, py, phx, phy] = self.pred[p];
            let range2 = self.pred_cfg.range * self.pred_cfg.range;
            let mut target: Option<(f32, usize, f32, f32)> = None;
            for &i in &self.live {
                let i = i as usize;
                if self.death_tick[i] != ALIVE {
                    continue;
                }
                let (dx, dy) = self.body.offset(px, py, self.x[i], self.y[i]);
                let d2 = dx * dx + dy * dy;
                if d2 < range2 && target.map_or(true, |t| d2 < t.0) {
                    target = Some((d2, i, dx, dy));
                }
            }
            let key = self.key.derive(tag::PREDATOR).derive(p as u64).derive(self.tick as u64 + 16);
            let speed = self.pred_cfg.speed;
            let (nx, ny, hx, hy) = match target {
                _ if self.pred_external => {
                    // A predator with a brain moves as its brain says.
                    let [turn, thrust] = self.pred_act[p];
                    let (s, c) = crate::detmath::sin_cos_small(turn.clamp(-1.0, 1.0) * self.body.max_turn);
                    let (hx, hy) = (phx * c - phy * s, phx * s + phy * c);
                    let n = (hx * hx + hy * hy).sqrt().max(1e-6);
                    let v = thrust.clamp(0.0, 1.0) * speed;
                    (px + hx / n * v, py + hy / n * v, hx / n, hy / n)
                }
                Some((d2, _, dx, dy)) => {
                    let d = d2.sqrt().max(1e-6);
                    let step = speed.min(d);
                    (px + dx / d * step, py + dy / d * step, dx / d, dy / d)
                }
                None => {
                    // Nothing in sight: wander.
                    let (s, c) = crate::detmath::sin_cos_small((key.derive(0).f32() - 0.5) * 0.6);
                    let (hx, hy) = (phx * c - phy * s, phx * s + phy * c);
                    (px + hx * speed * 0.5, py + hy * speed * 0.5, hx, hy)
                }
            };
            self.pred[p] = [nx.rem_euclid(self.body.w), ny.rem_euclid(self.body.h), hx, hy];
            let mut catch_gain = 0i64;
            if let Some((d2, i, _, _)) = target {
                let reach = speed + 0.2;
                if d2 < reach * reach {
                    // A strike. Others close to the target make it less sure.
                    let (tx, ty) = (self.x[i], self.y[i]);
                    let near = self.live.iter().filter(|&&j| j as usize != i && self.death_tick[j as usize] == ALIVE).filter(|&&j| {
                        let (dx, dy) = self.body.offset(tx, ty, self.x[j as usize], self.y[j as usize]);
                        dx * dx + dy * dy < 4.0
                    }).count();
                    let chance = 1.0 / (1.0 + self.pred_cfg.confusion * near as f64);
                    if key.derive(1).f64() < chance {
                        let e = std::mem::take(&mut self.energy[i]);
                        l.lost += e;
                        stored -= e;
                        self.death_tick[i] = self.tick;
                        self.caught += 1;
                        self.pred_caught[p] += 1;
                        died = true;
                        self.pred_rest[p] = self.pred_cfg.rest_after_kill;
                        catch_gain = self.e_pred_catch;
                    } else {
                        self.pred_rest[p] = self.pred_cfg.rest_after_miss;
                    }
                }
            }
            if self.pred_living {
                let thrust = self.pred_act[p][1].clamp(0.0, 1.0);
                stored += self.pred_settle(p, thrust, catch_gain, &mut l);
            }
        }
        if died {
            let dt = &self.death_tick;
            self.live.retain(|&i| dt[i as usize] == ALIVE);
        }
        // Regrow used-up food somewhere new: anywhere in the world, or
        // anywhere in the region it was eaten in.
        for j in 0..self.fx.len() {
            if self.famount[j] == 0 && self.fregrow[j] <= self.tick {
                if self.regrow_in_region {
                    self.regrow_food_in_place(j);
                } else {
                    self.place_food(j);
                }
                self.dirty = true;
            }
        }
        l.stored_after = stored;
        self.total_gained += l.gained;
        self.total_spent += l.spent;
        self.total_bad += l.bad_food;
        self.total_caught_energy += l.caught_energy;
        self.ledger = l;
        self.tick += 1;
    }

    /// One whole tick: sense, think, act, update, settle.
    pub fn step(&mut self, brain: &dyn Brain, states: &mut [f32]) {
        self.sense();
        brain.step(states, &self.live, &self.obs, &mut self.act);
        self.act_and_settle();
    }

    /// Hash of everything a viewer would draw. Used to check replays.
    pub fn digest(&self) -> u64 {
        let mut h = crate::key::hash_f32(&self.x) ^ crate::key::hash_f32(&self.y).rotate_left(17);
        h ^= crate::key::hash_f32(&self.hx).rotate_left(31) ^ crate::key::hash_f32(&self.fx).rotate_left(43);
        let mut e = self.tick as u64;
        for &v in &self.energy {
            e = e.wrapping_mul(0x100_0000_01b3).wrapping_add(v as u64);
        }
        for &a in &self.famount {
            e = e.wrapping_mul(0x100_0000_01b3).wrapping_add(a as u64);
        }
        h ^ e
    }
}
