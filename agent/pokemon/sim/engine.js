'use strict';
// A Monte-Carlo search over the real Pokémon Showdown rules engine (@pkmn/sim).
//
// The Python agent used to score a turn with hand-written heuristics, so every rule it had not
// been taught (Choice locks, Focus Sash vs Fake Out, Trick Room against Tailwind, ...) was a
// silent blind spot. Here the rules come from the engine itself: we rebuild the live battle,
// try each of our joint choices against the foe's likely replies, and play the game on a few turns
// with a cheap policy to see who is winning.
const { Battle, Dex, PRNG, toID } = require('../../../node_modules/@pkmn/sim');
const partnerSupport = require('../data/partner_support.json');
const {policyMove, assessOption, canFlinch, hitBlock} = require('./move-effects');
const {healthPath, currentOpponentHPRange, restoreHistory, resampleHits, sampleTargets, applyTargets} = require('./history');

const FORMAT = 'gen9doublescustomgame';
const STATS = ['atk', 'def', 'spa', 'spd', 'spe'];

// ---------------------------------------------------------------------------------------------
// rng
function mulberry(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------------------------
// building a battle from the live state

function toSet(m) {
  const s = m.set;
  return {
    name: s.species,
    species: s.species,
    item: s.item || '',
    ability: s.ability || '',
    moves: s.moves,
    nature: s.nature || 'Hardy',
    gender: s.gender || '',
    evs: s.evs || {},
    ivs: s.ivs || {},
    level: s.level || 50,
    // the sim defaults an unset Tera type to the species' first type, which is
    // also the right guess for a card that lists none
    teraType: s.teraType || undefined,
  };
}

function startBattle(ours, theirs, seed, { loadSnapshot = false } = {}) {
  const b = new Battle({
    formatid: FORMAT,
    seed: [seed & 0xffff, (seed >>> 8) & 0xffff, (seed >>> 16) & 0xffff, 7],
    p1: { name: 'us', team: ours.map(toSet) },
    p2: { name: 'them', team: theirs.map(toSet) },
  });
  if (loadSnapshot) {
    // Let Showdown place and initialize the leads without replaying their entry effects.
    // The actual sets stay intact for restores, clones and later switches.
    for (const side of b.sides) {
      for (const p of side.pokemon.slice(0, side.active.length)) {
        p.ability = '';
        p.item = '';
      }
    }
  }
  const order = (n) => 'team ' + Array.from({ length: Math.min(n, 6) }, (_, i) => i + 1).join('');
  b.makeChoices(order(ours.length), order(theirs.length));
  return b;
}

function restoreBattle(state, seed, sample = {}) {
  const sides = state.sides;
  const b = startBattle(sides[0].mons, sides[1].mons, seed, { loadSnapshot: true });
  b.turn = state.turn || b.turn;
  const sleepRng = mulberry(seed ^ 0xb7e15162);
  const paths = sides.map((side, s) => side.mons.map((m, i) =>
    healthPath(m, (s === 0 && m.observedHP?.max) || b.sides[s].pokemon[i].maxhp, s === 0)));
  const opponentHPRanges = sides[1].mons.map((m, i) => currentOpponentHPRange(m, b.p2.pokemon[i], paths[1][i]));
  const opponentHP = opponentHPRanges.map((range, i) => {
    if (!range) return b.p2.pokemon[i].maxhp;
    return sample.hp?.[i] ?? Math.floor((range.min + range.max) / 2);
  });
  injectSide(b, b.p1, sides[0], sleepRng);
  injectSide(b, b.p2, sides[1], sleepRng, opponentHP);
  const {uncertainTargets, uncertainHits} = restoreHistory(b, state, paths,
    sample.hitSeed === undefined ? null : mulberry(sample.hitSeed));
  applyTargets(b, sample.targets || sampleTargets(uncertainTargets, mulberry(seed ^ 0xd2511f53)));
  injectField(b, state);
  b.updateSpeed();
  const fs = state.forceSwitch || {};
  let forced = false;
  let pivotPriority = Infinity;
  [fs.ours || [], fs.theirs || []].forEach((flags, sideIdx) => {
    flags.forEach((flag, slot) => {
      const mon = b.sides[sideIdx].active[slot];
      if (flag && mon) {
        const move = b.dex.moves.get(sides[sideIdx].mons[slot].switchMove);
        mon.switchFlag = move.selfSwitch ? move.id : true;
        if (move.selfSwitch) pivotPriority = movePriority(b, mon, move.id, 0);
        forced = true;
      }
    });
  });
  if (forced) {
    // A KO replacement starts after upkeep. A pivot still has the tail of this turn's queue.
    b.midTurn = true;
    if (Array.isArray(state.pendingMoves)) {
      if (state.pendingMoves.length) restorePendingMoves(b, state.pendingMoves, pivotPriority, mulberry(seed));
      b.queue.addChoice({ choice: 'residual' });
    }
  }
  const liveMoves = sides[0].mons.slice(0, 2).map((m, slot) => {
    const options = state.rootOptions?.[slot];
    return options ? options.filter(o => o.type === 'move').map(o => toID(o.move_id)) : m.requestMoves;
  });
  refreshRequest(b, forced ? 'switch' : 'move', liveMoves);
  return {battle: b, opponentHPRanges, paths, uncertainTargets, uncertainHits};
}

function build(state, seed) {
  return restoreBattle(state, seed).battle;
}

function movePriority(b, pokemon, id, targetLoc) {
  const action = { choice: 'move', pokemon, move: b.dex.getActiveMove(id), targetLoc, fractionalPriority: 0 };
  b.getActionSpeed(action);
  return action.priority;
}

function restorePendingMoves(b, orders, pivotPriority, rng) {
  refreshRequest(b, 'move');
  for (const order of orders) {
    const pokemon = b.sides[order.side].active[order.slot];
    let moveid = order.move;
    let targetLoc = order.target || 0;
    if (!moveid) {
      // Hidden orders were chosen before the replacement was revealed.
      let options = slotOptions(b, order.side, order.slot).filter(o => o.kind === 'move');
      const eligible = options.filter(o => movePriority(b, pokemon, o.id, o.target) <= pivotPriority);
      if (eligible.length) options = eligible;
      options = preferUsableMoves(options);
      if (!options.length) options = [{ kind: 'move', id: 'struggle', target: 0 }];
      const scores = options.map(o => moveScore(b, order.side, order.slot, o));
      const picked = options[softmaxPick(rng, scores, 9)];
      moveid = picked.id;
      targetLoc = picked.target;
    }
    b.queue.insertChoice({ choice: 'move', pokemon, moveid, targetLoc, fractionalPriority: 0 }, true);
  }
}

function sampleSleep(p, bounds, rng) {
  // Gen 9 decrements before checking for wake-up. A missing start may be mid-sleep.
  const {min, max, elapsed} = bounds || {min: 1, max: 4, elapsed: 0};
  const time = min === max ? min : min + Math.floor(rng() * (max - min + 1));
  const startTime = Math.max(2, Math.min(4, time + elapsed));
  Object.assign(p.statusState, {time, startTime, sleepFloor: min + startTime - time});
}

function injectSide(b, side, spec, sleepRng, opponentHP) {
  spec.mons.forEach((m, i) => {
    const p = side.pokemon[i];
    if (!p) return;
    const ability = b.dex.abilities.get(m.currentAbility || '');
    const item = b.dex.items.get(m.currentItem || '');
    p.ability = p.isActive && ability.exists ? ability.id : p.baseAbility;
    p.item = item.exists ? item.id : b.dex.items.get(m.itemConsumed ? '' : p.set.item).id;
    if (!opponentHP && m.observedHP) p.baseMaxhp = p.maxhp = m.observedHP.max;
    if (m.hpFrac <= 0 || m.fainted) {
      p.hp = 0;
      // switchIn clears the outgoing fainted Pokémon's status when its slot is filled.
      p.status = i < side.active.length ? 'fnt' : '';
      p.fainted = true;
      p.faintQueued = false;
      p.isActive = false;
      p.isStarted = false;
      side.pokemonLeft = Math.max(0, side.pokemonLeft - 1);
      side.totalFainted++;
    }
    p.abilityState = b.initEffectState({ id: p.ability, target: p });
    p.itemState = b.initEffectState({ id: p.item, target: p });
    for (const ms of p.moveSlots) {
      const remaining = m.currentPP?.[ms.id] ?? (ms.maxpp - (m.ppUsed?.[ms.id] || 0));
      ms.pp = Math.max(0, Math.min(ms.maxpp, remaining));
    }
    p.activeMoveActions = m.moveActions || 0;
    p.activeTurns = m.activeTurns ?? p.activeMoveActions;
    if (p.fainted) return;
    if (p.isActive && p.item === 'boosterenergy') p.itemState.started = true;
    if (p.isActive && m.fallen && p.ability === 'supremeoverlord') p.abilityState.fallen = m.fallen;
    p.hp = opponentHP?.[i] ?? m.observedHP?.hp ?? Math.max(1, Math.round(m.hpFrac * p.maxhp));
    if (m.status) {
      p.status = m.status;
      p.statusState = b.initEffectState({ id: m.status, target: p });
      if (m.status === 'slp') sampleSleep(p, m.sleepTime, sleepRng);
    }
    p.clearBoosts();
    p.setBoost(m.boosts || {});
    if (m.terastallized) {
      // the live board says this Pokémon has already Terastallized: adopt that
      // type so typing, STAB and damage match what the opponent actually has
      p.teraType = m.terastallized;
      p.terastallized = m.terastallized;
    } else if (p.isActive && m.currentTypes) {
      p.setType(m.currentTypes, true);
    }
    if (!p.isActive) return;
    if (m.lastMove) p.lastMove = b.dex.getActiveMove(m.lastMove);
    if (m.paradoxBoost?.bestStat) {
      const { id, bestStat, fromBooster } = m.paradoxBoost;
      p.volatiles[id] = b.initEffectState({ id, target: p, bestStat, fromBooster });
    }
    if (m.choiceLock && p.hasMove(m.choiceLock)) {
      p.volatiles['choicelock'] = { id: 'choicelock', target: p, move: m.choiceLock };
    }
    if (m.protectedLast) {
      p.volatiles['stall'] = { id: 'stall', target: p, duration: 1, counter: 3 };
    }
    for (const v of m.volatiles || []) {
      try {
        p.addVolatile(v);
      } catch (e) {
        /* an effect the engine cannot start from here: skip it */
      }
    }
    for (const [id, effect] of Object.entries(m.moveEffects || {})) {
      if ((id === 'encore' || id === 'disable') && !p.hasMove(effect.move || '')) continue;
      // Loading Encore via addVolatile would select a new move and start its timer again.
      p.volatiles[id] = b.initEffectState({ id, target: p, ...effect });
    }
  });
  for (const [cond, value] of Object.entries(spec.conditions || {})) {
    const {duration, layers} = typeof value === 'number' ? {duration: value} : value;
    const setterSide = cond === 'spikes' ? side.foe : side;
    const src = setterSide.active.find(p => p && !p.fainted) || setterSide.active[0];
    const state = observedCondition(b, cond, src, duration, side, spec.conditionSources?.[cond]);
    if (layers) state.layers = layers;
    side.sideConditions[cond] = state;
  }
  for (const { slot, sourceIndex, castTurn } of spec.wishes || []) {
    // Start Wish on its original turn so Showdown records the caster's HP and timer.
    const currentTurn = b.turn;
    b.turn = castTurn;
    side.addSlotCondition(slot, 'wish', side.pokemon[sourceIndex]);
    b.turn = currentTurn;
    // The caster may now be on the bench. Wish resolves on the original field position.
    side.slotConditions[slot].wish.sourceSlot = side.active[slot].getSlot();
  }
}

// Install an existing effect without firing FieldStart, TerrainChange or SideConditionStart again.
function observedCondition(b, id, source, left, target, origin) {
  if (origin) source = b.sides[origin.side].pokemon[origin.index];
  const condition = b.dex.conditions.get(id);
  const duration = left || (condition.durationCallback
    ? condition.durationCallback.call(b, source, source, condition) : condition.duration);
  // The setter can be on the bench now. Preserve the slot occupied at activation.
  const sourceSlot = origin ? source.side.id + 'ab'[origin.slot] : source.getSlot();
  const state = { id, source, sourceSlot, duration };
  if (target) state.target = target;
  return b.initEffectState(state);
}

function injectField(b, state) {
  const src = b.sides[0].active.find((p) => p && !p.fainted) || b.sides[0].active[0];
  for (const kind of ['weather', 'terrain']) {
    const id = state[kind] || '';
    b.field[kind] = id;
    b.field[`${kind}State`] = id
      ? observedCondition(b, id, src, state[`${kind}Left`], null, state.fieldSources?.[id]) : b.initEffectState({ id });
  }
  if (state.trickRoom) {
    b.field.pseudoWeather.trickroom = observedCondition(b, 'trickroom', src, state.trickRoom, null, state.fieldSources?.trickroom);
  }
}

function refreshRequest(b, kind, liveMoves) {
  if (kind === 'switch') {
    b.makeRequest('switch');
    return;
  }
  for (const side of b.sides) {
    for (const p of side.active) {
      if (!p || p.fainted) continue;
      // The observed abilities and items are now active, including any trapping effects.
      p.trapped = p.maybeTrapped = false;
      b.runEvent('TrapPokemon', p);
      if (!p.knownType || b.dex.getImmunity('trapped', p)) b.runEvent('MaybeTrapPokemon', p);
      for (const ms of p.moveSlots) {
        ms.disabled = false;
        ms.disabledSource = '';
      }
      b.runEvent('DisableMove', p);
      for (const ms of p.moveSlots) {
        const move = b.dex.getActiveMove(ms.id);
        b.singleEvent('DisableMove', move, null, p);
        if (move.flags.cantusetwice && p.lastMove?.id === ms.id) p.disableMove(ms.id);
        // This private request applies to our current choice only. Showdown refreshes it next turn.
        const allowed = side.n === 0 && liveMoves?.[p.position];
        if (allowed && !allowed.includes(ms.id)) p.disableMove(ms.id);
      }
    }
  }
  b.makeRequest('move');
}

// toJSON() alone shares mutable objects with the original, so a clone must come from the string.
function snapshot(b) {
  return JSON.stringify(b.toJSON());
}

function clone(b, opponentHP) {
  const serialized = typeof b === 'string' ? b : snapshot(b);
  if (!opponentHP) return Battle.fromJSON(serialized);
  // Set HP before Showdown regenerates the active requests from the snapshot.
  const state = JSON.parse(serialized);
  opponentHP.forEach((hp, i) => { state.sides[1].pokemon[i].hp = hp; });
  return Battle.fromJSON(state);
}

// ---------------------------------------------------------------------------------------------
// legal options and the heuristic policy

function canTargetPartner(move) {
  return partnerSupport.mixedTargetMoves.includes(move.id) ||
    (move.category === 'Status' && partnerSupport.allyTargets.includes(move.target));
}

function slotOptions(b, sideIdx, slot) {
  const side = b.sides[sideIdx];
  const mon = side.active[slot];
  const req = side.activeRequest;
  if (!req) return [{ kind: 'pass', str: 'pass' }];
  if (b.requestState === 'switch') {
    if (!req.forceSwitch || !req.forceSwitch[slot]) return [{ kind: 'pass', str: 'pass' }];
    const options = switchOptions(side);
    if (side.choice.forcedPassesLeft > 0) options.push({ kind: 'pass', str: 'pass' });
    return options;
  }
  if (!mon || mon.fainted || mon.hp <= 0 || !req.active || !req.active[slot]) {
    return [{ kind: 'pass', str: 'pass' }];
  }
  const out = [];
  const act = req.active[slot];
  const partnerLoc = slot === 0 ? -2 : -1;
  const locations = [1, 2, partnerLoc, -(slot + 1)];
  let lastResortMove;
  act.moves.forEach((mv, i) => {
    if (mv.disabled || !mv.id) return;
    const idx = i + 1;
    const move = policyMove(b, mon, b.dex.moves.get(mv.id));
    if (!b.actions.targetTypeChoices(mv.target)) {
      out.push(assessOption(b, mon, move, { kind: 'move', id: mv.id, str: `move ${idx}`, target: 0 }));
      return;
    }
    // Our worker always occupies local side 0. An opponent may deliberately attack its partner.
    const avoidPartner = sideIdx === 0 ? !canTargetPartner(move) :
      (mv.target === 'normal' || mv.target === 'any') && move.category === 'Status';
    for (const loc of locations) {
      if ((avoidPartner && loc === partnerLoc) || !b.validTargetLoc(loc, mon, mv.target)) continue;
      const target = mon.getAtLoc(loc);
      const option = { kind: 'move', id: mv.id, str: `move ${idx} ${loc}`, target: loc };
      if (target && target.hp > 0 && !target.fainted) out.push(assessOption(b, mon, move, option));
      else if (!lastResortMove) lastResortMove = option;
    }
  });
  if (!act.trapped && !act.maybeTrapped) out.push(...switchOptions(side));
  // A lone Pokémon locked into an ally move must still submit that move if it cannot switch.
  if (!out.length) out.push(lastResortMove || { kind: 'move', id: 'struggle', str: 'move 1', target: 0 });
  return out;
}

function switchOptions(side) {
  const out = [];
  side.pokemon.forEach((p, i) => {
    if (i < side.active.length || p.fainted || p.hp <= 0) return;
    out.push({ kind: 'switch', index: i + 1, species: p.species.name, str: `switch ${i + 1}` });
  });
  return out;
}

function preferUsableMoves(options) {
  if (!options.some(o => o.fails)) return options;
  const usable = options.filter(o => !o.fails);
  return usable.length ? usable : options;
}

function effectiveness(moveType, target) {
  const types = target.getTypes();
  let e = 1;
  for (const t of types) e *= Math.pow(2, Dex.getEffectiveness(moveType, t));
  return e;
}

function boostMult(n) {
  return n >= 0 ? (2 + n) / 2 : 2 / (2 - n);
}

// the stat with its boosts, without running events (those need a move in flight)
function statOf(p, stat) {
  return Math.max(1, Math.floor(p.storedStats[stat] * boostMult(p.boosts[stat] || 0)));
}

// expected damage of `mv` from `src` on `tgt`, as a percent of tgt's max HP (a rough rollout estimate)
function damagePct(src, tgt, mv) {
  if (mv.category === 'Status' || !mv.basePower) return 0;
  const cat = mv.category === 'Physical' ? ['atk', 'def'] : ['spa', 'spd'];
  let atkStat = cat[0];
  let defStat = cat[1];
  if (mv.overrideOffensiveStat) atkStat = mv.overrideOffensiveStat;
  if (mv.overrideDefensivePokemon === 'target') {
    /* foul play: target's attack */
  }
  const A = mv.id === 'bodypress' ? statOf(src, 'def') : mv.id === 'foulplay' ? statOf(tgt, 'atk') : statOf(src, atkStat);
  const D = statOf(tgt, defStat);
  let bp = mv.basePower;
  if (mv.multihit) bp *= Array.isArray(mv.multihit) ? 3 : mv.multihit;
  let dmg = Math.floor(Math.floor((22 * bp * A) / D) / 50) + 2;
  const eff = effectiveness(mv.type, tgt);
  if (src.hasType(mv.type)) dmg *= 1.5;
  dmg *= eff;
  const item = src.item;
  if (item === 'lifeorb') dmg *= 1.3;
  if (item === 'choiceband' && cat[0] === 'atk') dmg *= 1.5;
  if (item === 'choicespecs' && cat[0] === 'spa') dmg *= 1.5;
  if (src.status === 'brn' && mv.category === 'Physical') dmg *= 0.5;
  const acc = mv.accuracy === true ? 1 : mv.accuracy / 100;
  return ((dmg * acc) / tgt.maxhp) * 100;
}


// A sleep or paralysis on a healthy, non-immune foe costs it several turns; the greedy score used to
// treat Spore like a 6-point utility move, so rollouts never saw the foe's Amoonguss put our team to sleep.
const SLEEPERS = new Set(['spore', 'sleeppowder', 'hypnosis', 'sing', 'lovelykiss', 'yawn']);
function ailmentScore(b, sideIdx, opt, mv, foes) {
  const foe = b.sides[1 - sideIdx];
  const tgt = opt.target > 0 ? foe.active[opt.target - 1] : null;
  const pool = tgt ? [tgt] : foes;
  let best = -30;
  for (const t of pool) {
    if (!t || t.fainted || t.hp <= 0 || opt.blocked?.includes(t)) continue;
    let v = SLEEPERS.has(mv.id) ? 62 : mv.id === 'thunderwave' || mv.id === 'glare' ? 34 : 30;
    if (t.status || t.volatiles['substitute']) v = -30;
    else if (mv.id === 'willowisp' && t.hasAbility('guts')) v = -30;
    else if (SLEEPERS.has(mv.id) && (t.hasAbility('insomnia') || t.hasAbility('vitalspirit') || t.hasAbility('sweetveil'))) v = -30;
    else if (mv.id === 'yawn' && t.isGrounded() && ['electricterrain', 'mistyterrain'].includes(b.field.terrain)) v = -30;
    best = Math.max(best, v);
  }
  return best;
}

function moveScore(b, sideIdx, slot, opt) {
  const side = b.sides[sideIdx];
  const foe = b.sides[1 - sideIdx];
  const me = side.active[slot];
  if (opt.kind === 'pass') return 0;
  if (opt.kind === 'switch') return 2;
  if (opt.fails) return -100;
  const mv = opt.move || Dex.moves.get(opt.id);
  const foes = foe.active.filter((p) => p && !p.fainted && p.hp > 0);
  const isAlly = (t) => t < 0;
  if (mv.category !== 'Status') {
    const spread = mv.target === 'allAdjacentFoes' || mv.target === 'allAdjacent';
    const hit = (tgt, mult) => {
      // Opposing targets were assessed when the option was built. Check the live partner, too.
      if (tgt.side === side && hitBlock(b, me, mv, tgt)) return 0;
      const pct = damagePct(me, tgt, mv) * mult;
      const real = Math.min(pct, (tgt.hp / tgt.maxhp) * 100);
      return real + (pct >= (tgt.hp / tgt.maxhp) * 100 ? 40 : 0);
    };
    // Only a switch or redirection makes this line work. Simulate those replies normally.
    if (opt.conditional) return 0.25 * hit(opt.conditional.target, 1);
    let s = 0;
    const prio = mv.priority > 0 ? 1.1 : 1;
    if (spread) {
      for (const f of foes) if (!opt.blocked?.includes(f)) s += hit(f, 0.75);
      if (mv.target === 'allAdjacent') {
        const ally = side.active[1 - slot];
        if (ally && !ally.fainted) s -= hit(ally, 0.75);
      }
      return s * prio;
    }
    if (isAlly(opt.target)) {
      const ally = side.active[1 - slot];
      if (mv.id === 'pollenpuff' && ally && !ally.fainted) {
        return 100 * Math.min(0.5, 1 - ally.hp / ally.maxhp);
      }
      return ally && !ally.fainted ? -hit(ally, 1) - 10 : -50;
    }
    const tgt = foe.active[opt.target - 1];
    if (!tgt || tgt.fainted || tgt.hp <= 0) return -50;
    if (mv.id === 'fakeout' && canFlinch(me, mv, tgt)) return hit(tgt, 1) + 75;
    if (mv.id === 'suckerpunch') return hit(tgt, 1) * 0.7;
    return hit(tgt, 1) * prio;
  }
  // status moves
  if (opt.conditional) return 5;
  switch (mv.id) {
    case 'protect':
    case 'detect':
    case 'spikyshield':
    case 'kingsshield':
    case 'banefulbunker':
    case 'silktrap':
    case 'obstruct':
      return me.volatiles['stall'] ? -20 : 14;
    case 'tailwind':
      return side.sideConditions['tailwind'] ? -20 : 38;
    case 'trickroom': {
      const mine = side.active.filter((p) => p && !p.fainted).reduce((a, p) => a + statOf(p, 'spe'), 0);
      const theirs = foes.reduce((a, p) => a + statOf(p, 'spe'), 0);
      const on = !!b.field.pseudoWeather['trickroom'];
      return on ? (mine > theirs ? 40 : -20) : (mine < theirs ? 42 : -10);
    }
    case 'recover':
    case 'roost':
    case 'softboiled':
    case 'slackoff':
    case 'moonlight':
    case 'morningsun':
    case 'synthesis':
    case 'shoreup':
    case 'milkdrink':
    case 'healorder': {
      // a heal at full health is a wasted turn (a Milotic once Recovered at 202/202 into a Wood Hammer)
      const missing = 1 - me.hp / me.maxhp;
      return missing < 0.2 ? -40 : 70 * missing;
    }
    case 'helpinghand':
      return 12;
    case 'followme':
    case 'ragepowder':
      return 20;
    case 'spore':
    case 'sleeppowder':
    case 'hypnosis':
    case 'sing':
    case 'lovelykiss':
    case 'yawn':
    case 'willowisp':
    case 'thunderwave':
    case 'glare':
    case 'toxic':
      return ailmentScore(b, sideIdx, opt, mv, foes);
    case 'taunt':
      return 18;
    case 'partingshot':
      return 14;
    case 'swordsdance':
    case 'nastyplot':
    case 'calmmind':
    case 'dragondance':
      return 16;
    default:
      return 6;
  }
}

function softmaxPick(rng, scores, temp) {
  let mx = -Infinity;
  for (const s of scores) mx = Math.max(mx, s);
  const w = scores.map((s) => Math.exp((s - mx) / temp));
  const tot = w.reduce((a, v) => a + v, 0);
  let r = rng() * tot;
  for (let i = 0; i < w.length; i++) {
    r -= w[i];
    if (r <= 0) return i;
  }
  return w.length - 1;
}

// A joint choice for one side under the rollout policy.
function policyChoice(b, sideIdx, rng, temp) {
  if (b.requestState === 'switch' && b.sides[sideIdx].choice.forcedPassesLeft > 0) {
    // Choose a complete replacement: the only reserve can occupy either empty slot.
    const replacements = jointCombos(b, sideIdx);
    return replacements[Math.floor(rng() * replacements.length)];
  }
  const side = b.sides[sideIdx];
  const menus = [0, 1].map(slot => slotOptions(b, sideIdx, slot));
  const playable = menus.map(preferUsableMoves);
  if (playable.some((options, slot) => options !== menus[slot] && options.every(o => o.kind === 'switch'))) {
    // A shared reserve may be the only way one of two allies can avoid a guaranteed failure.
    const pairs = jointCombos(b, sideIdx);
    if (pairs.length) return pairs[softmaxPick(rng, pairs.map(c => comboScore(b, sideIdx, c)), temp)];
  }
  const picks = [];
  const takenSwitch = new Set();
  for (let slot = 0; slot < 2; slot++) {
    let opts = playable[slot].filter((o) => !(o.kind === 'switch' && takenSwitch.has(o.index)));
    if (!opts.length) opts = [{ kind: 'pass', str: 'pass' }];
    const scores = opts.map((o) => moveScore(b, sideIdx, slot, o));
    const o = opts[softmaxPick(rng, scores, temp)];
    if (o.kind === 'switch') takenSwitch.add(o.index);
    picks.push(o);
  }
  return picks;
}

const joinChoice = (picks) => picks.map((p) => p.str).join(', ');
// a side that has no request this step (the foe, while only we must replace a fainted Pokémon) sends ''
const joinFor = (b, sideIdx, picks) => (b.sides[sideIdx].requestState ? joinChoice(picks) : '');

// ---------------------------------------------------------------------------------------------
// evaluation and rollouts

function sideValue(side) {
  let v = 0;
  for (const p of side.pokemon) {
    if (p.fainted || p.hp <= 0) continue;
    v += 0.35 + 0.65 * (p.hp / p.maxhp);
  }
  return v;
}

function evaluate(b) {
  if (b.ended) return b.winner === 'us' ? 1 : b.winner === 'them' ? 0 : 0.5;
  const d = sideValue(b.sides[0]) - sideValue(b.sides[1]);
  return 1 / (1 + Math.exp(-1.3 * d));
}

const STEP_ERRORS = { n: 0, first: null };
function step(b, ...choices) {
  try {
    b.makeChoices(...choices);
    return true;
  } catch (e) {
    STEP_ERRORS.n++;
    if (!STEP_ERRORS.first) STEP_ERRORS.first = String((e && e.message) || e).slice(0, 200);
    return false;
  }
}

function playOut(b, rng, depth, temp) {
  for (let d = 0; d < depth && !b.ended; d++) {
    if (b.requestState === 'switch') {
      const c0 = joinFor(b, 0, policyChoice(b, 0, rng, 4));
      const c1 = joinFor(b, 1, policyChoice(b, 1, rng, 4));
      if (!step(b, c0, c1)) return null;
      d--;
      if (b.turn > 40) break;
      continue;
    }
    const c0 = joinFor(b, 0, policyChoice(b, 0, rng, temp));
    const c1 = joinFor(b, 1, policyChoice(b, 1, rng, temp));
    if (!step(b, c0, c1)) return null;
  }
  return evaluate(b);
}

// ---------------------------------------------------------------------------------------------
// the search

const PROTECTS = new Set(['protect', 'detect', 'spikyshield', 'kingsshield', 'banefulbunker', 'silktrap', 'obstruct']);
const REPLY_TEMPERATURE = 45;

// Keep coverage for support moves and for switches that can change whether an attack connects.
function diverseOptions(b, sideIdx, slot, k, offered, switches) {
  let opts = slotOptions(b, sideIdx, slot);
  if (switches) opts = opts.filter(o => o.kind !== 'switch' || switches.includes(toID(o.species)));
  if (offered) {
    opts = opts.filter(o => offered.some(entry => {
      if (o.kind !== entry.type) return false;
      if (o.kind === 'switch') return toID(o.species) === toID(entry.species);
      if (o.kind === 'pass') return true;
      return o.id === toID(entry.move_id) && (!entry.targets?.length || entry.targets.includes(o.target));
    }));
  }
  // A usable move never competes for a partner's reserve. Keep forced failures only if needed.
  if (opts.some(o => o.kind === 'move' && !o.fails)) opts = preferUsableMoves(opts);
  if (!k || opts.length <= k) return opts;
  const scored = opts.map((o) => ({ o, s: moveScore(b, sideIdx, slot, o) })).sort((a, c) => c.s - a.s);
  const picked = scored.slice(0, k).map((x) => x.o);
  const have = new Set(picked);
  const addBest = (pred) => {
    const hit = scored.find((x) => pred(x.o) && !have.has(x.o));
    if (hit) {
      picked.push(hit.o);
      have.add(hit.o);
    }
  };
  const isProtect = (o) => o.kind === 'move' && PROTECTS.has(o.id);
  if (!picked.some(isProtect)) addBest(isProtect);
  const isStatus = (o) => o.kind === 'move' && !isProtect(o) && Dex.moves.get(o.id).category === 'Status';
  if (!picked.some(isStatus)) addBest(isStatus);
  // Two partners may share their only reserve; one still needs a legal move in that joint order.
  if (opts.some(o => o.fails) && !picked.some(o => o.fails)) addBest(o => o.fails);
  for (const {o} of scored) {
    if (!have.has(o) && (o.kind === 'switch' || o.conditional)) picked.push(o);
  }
  return picked;
}

function jointCombos(b, sideIdx, k, offered, switches) {
  const o0 = diverseOptions(b, sideIdx, 0, k, offered?.[0], switches && (switches[0] || []));
  const o1 = diverseOptions(b, sideIdx, 1, k, offered?.[1], switches && (switches[1] || []));
  const required = b.requestState === 'switch' ? b.sides[sideIdx].choice.forcedSwitchesLeft : null;
  let fewestFailures = Infinity;
  const out = [];
  for (const a of o0) {
    for (const c of o1) {
      if (a.kind === 'switch' && c.kind === 'switch' && a.index === c.index) continue;
      if (required !== null && Number(a.kind === 'switch') + Number(c.kind === 'switch') !== required) continue;
      const failures = Number(Boolean(a.fails)) + Number(Boolean(c.fails));
      if (failures < fewestFailures) {
        fewestFailures = failures;
        out.length = 0;
      }
      if (failures === fewestFailures) out.push([a, c]);
    }
  }
  return out;
}

function comboScore(b, sideIdx, combo) {
  return combo.reduce((s, o, slot) => s + moveScore(b, sideIdx, slot, o), 0);
}

function matchesSwitch(combo, change) {
  const option = combo[change.slot];
  return option.kind === 'switch' && option.index === change.into.position + 1;
}

// At the root, test a switch and its partner's committed move together. Use the same
// plausible attacks and the same starting RNG for every reply, including staying in.
function switchThreats(ours) {
  const best = ours[0];
  const threats = new Set([best]);
  for (const target of [1, 2]) {
    let mostHits = 0;
    let focus;
    for (const plan of ours) {
      if (plan.pre < best.pre - REPLY_TEMPERATURE) break;
      const hits = plan.combo.filter(o => o.move && !o.fails && o.move.category !== 'Status' &&
        (o.target === target || ['allAdjacent', 'allAdjacentFoes'].includes(o.move.target))).length;
      if (hits > mostHits) {
        mostHits = hits;
        focus = plan;
      }
    }
    if (focus) threats.add(focus);
  }
  return [...threats].map(p => ({choice: joinChoice(p.combo), weight: Math.exp((p.pre - best.pre) / REPLY_TEMPERATURE)}));
}

function switchPosition(side) {
  // sideValue accounts for HP (including entry hazards and recovery) and surviving Pokémon.
  let value = 100 * sideValue(side);
  for (const mon of side.pokemon) {
    if (!mon.hp) continue;
    if (mon.status) value -= ['slp', 'frz'].includes(mon.status) ? 24 : 12;
    if (!mon.isActive) continue;
    for (const stat of STATS) value += 4 * mon.boosts[stat];
    // A safe entry can improve next turn's matchup even when it takes no hit this turn.
    if (side.requestState === 'move') {
      const options = slotOptions(side.battle, side.n, mon.position).filter(o => o.kind === 'move');
      const best = options.reduce((score, o) => Math.max(score, moveScore(side.battle, side.n, mon.position, o)), 0);
      value += 0.15 * best;
    }
  }
  if (side.sideConditions.tailwind) value += 12;
  return value;
}

function singleSwitchKey(plan) {
  const slot = plan.combo.findIndex(o => o.kind === 'switch');
  return slot >= 0 && plan.combo[1 - slot].kind === 'move' ? slot + '/' + plan.combo[slot].index : null;
}

function rankSwitchReplies(base, ours, switches, stays, deadline) {
  const original = snapshot(base);
  const threats = switchThreats(ours);
  const weight = threats.reduce((sum, t) => sum + t.weight, 0);
  const scores = new Map();
  const probe = plan => {
    if (scores.has(plan)) return scores.get(plan);
    const choice = joinChoice(plan.combo);
    let value = 0;
    for (const threat of threats) {
      if (Date.now() >= deadline) return null;
      const b = clone(original);
      try {
        if (!step(b, threat.choice, choice)) return -Infinity;
        // A pivot can interrupt the turn before the partner moves. Complete that turn
        // with Showdown's deterministic legal replacements, without playing another turn.
        while (!b.ended && b.turn === base.turn && b.requestState === 'switch') {
          if (!step(b)) return -Infinity;
        }
        const outcome = b.ended ? 500 * (1 - 2 * evaluate(b)) : switchPosition(b.p2) - switchPosition(b.p1);
        value += threat.weight * outcome;
      } finally {
        b.destroy();
      }
    }
    value /= weight;
    scores.set(plan, value);
    return value;
  };
  // Allow some uncertainty in a one-turn forecast: 12 points is about 18% of one
  // Pokémon's HP. Release the reservation for switches clearly worse than staying.
  const reference = probe(stays[0]);
  if (!Number.isFinite(reference)) return [];
  const ranked = [];
  for (const plan of switches) {
    const partner = plan.combo.findIndex(o => o.kind === 'move');
    const samePartner = stays.find(p => p.combo[partner] === plan.combo[partner]);
    const value = probe(plan);
    if (value === null) return [];
    // Holding the partner's move fixed isolates what the switch contributes. A strong
    // partner alone should not displace a stay reply from the ordinary shortlist.
    if (!samePartner || value < reference - 12) continue;
    const paired = probe(samePartner);
    if (paired === null) return [];
    if (Number.isFinite(paired) && value >= paired) ranked.push({plan, key: singleSwitchKey(plan), value});
  }
  return ranked.sort((a, b) => b.value - a.value);
}

function reserveSwitchReplies(selected, plans, limit, quota, base, ours, deadline) {
  const keys = new Set();
  let used = 0;
  for (const plan of selected) {
    const key = singleSwitchKey(plan);
    if (key) {
      keys.add(key);
      used++;
    }
  }
  if (used >= quota || selected.size >= limit || Date.now() >= deadline) return;
  const switches = plans.filter(p => !selected.has(p) && singleSwitchKey(p) &&
    !p.combo.some(o => o.fails || o.id === 'helpinghand'));
  const stays = plans.filter(p => p.combo.every(o => o.kind !== 'switch'));
  if (!stays.length || !switches.length) return;
  const ranked = rankSwitchReplies(base, ours, switches, stays, deadline);
  if (!ranked.length) return;
  const reserved = Math.min(quota, used + ranked.length);

  // Replace existing switch slots first. Only displace other replies for the
  // shortfall up to the quota, retaining their original relative order.
  const ordinary = new Set(selected);
  for (const plan of plans) {
    if (ordinary.size >= limit) break;
    ordinary.add(plan);
  }
  selected.add(stays[0]);
  let others = selected.size - used;
  for (const plan of ordinary) {
    if (others >= limit - reserved || selected.size >= limit) break;
    if (!selected.has(plan) && !singleSwitchKey(plan)) {
      selected.add(plan);
      others++;
    }
  }
  for (const distinct of [true, false]) {
    for (const {plan, key} of ranked) {
      if (used >= quota || selected.size >= limit) return;
      if (selected.has(plan) || (distinct && keys.has(key))) continue;
      selected.add(plan);
      keys.add(key);
      used++;
    }
  }
}

// Preserve one representative for a change of occupant or terrain when pruning a sorted plan list.
function shortlist(plans, limit, side, changes, switchQuota = 0, ours, deadline) {
  if (plans.length <= limit || limit === 1) return plans.slice(0, limit);
  const selected = new Set();
  const include = predicate => {
    if (selected.size >= limit) return;
    const plan = plans.find(predicate);
    if (plan) selected.add(plan);
  };
  if (changes.length) include(p => p.combo.every(o => o.kind !== 'switch'));
  for (const change of changes) include(p => matchesSwitch(p.combo, change));
  if (selected.size < limit) selected.add(plans[0]);
  const seen = new Set();
  for (const plan of plans) {
    if (selected.size >= limit) break;
    plan.combo.forEach((o, slot) => {
      if (!o.conditional) return;
      const change = o.conditional.change;
      if (change?.into?.side === side && !matchesSwitch(plan.combo, change)) return;
      const key = slot + '/' + o.str;
      if (!seen.has(key)) {
        selected.add(plan);
        seen.add(key);
      }
    });
  }
  if (switchQuota > 0 && side.battle.requestState === 'move') {
    reserveSwitchReplies(selected, plans, limit, Math.min(switchQuota, limit - 1), side.battle, ours, deadline);
  }
  for (const plan of plans) {
    if (selected.size >= limit) break;
    selected.add(plan);
  }
  return plans.filter(p => selected.has(p));
}

function describe(b, sideIdx, combo) {
  return combo.map((o, slot) => {
    const me = b.sides[sideIdx].active[slot];
    const who = me ? me.species.name : '?';
    if (o.kind === 'pass') return { slot, type: 'pass' };
    if (o.kind === 'switch') return { slot, type: 'switch', species: o.species, from: who };
    return { slot, type: 'move', move_id: o.id, target: o.target, from: who };
  });
}

function prepareSearch(state, budgetMs, opts) {
  const t0 = Date.now();
  const root = restoreBattle(state, state.seed || 12345);
  return {
    battle: root.battle, opponentHPRanges: root.opponentHPRanges,
    run: approvedMs => searchFromBattle(state, root, approvedMs ?? budgetMs, opts || {},
      approvedMs === undefined ? t0 : Date.now()),
  };
}

function search(state, budgetMs, opts) {
  return prepareSearch(state, budgetMs, opts).run();
}

// Every candidate in a round faces the same HP. For each opponent, cover the
// whole interval before drawing that Pokémon's values again.
function opponentHPSampler(ranges, seed) {
  const rng = mulberry(seed ^ 0x9e3779b9);
  const uncertain = [];
  ranges.forEach((range, index) => {
    if (range && range.min < range.max) uncertain.push({...range, index, remaining: []});
  });
  return () => {
    if (!uncertain.length) return undefined;
    const sample = [];
    for (const {min, max, index, remaining} of uncertain) {
      if (!remaining.length) {
        for (let hp = min; hp <= max; hp++) remaining.push(hp);
      }
      const pick = Math.floor(rng() * remaining.length);
      sample[index] = remaining.splice(pick, 1)[0];
    }
    return sample;
  };
}

function searchWorld(state, root, opts, probeDeadline) {
  const {battle: base, opponentHPRanges, paths, uncertainTargets, uncertainHits} = root;
  const rng = mulberry(state.seed || 12345);
  const targetRng = mulberry((state.seed || 12345) ^ 0xd2511f53);
  const hitRng = mulberry((state.seed || 12345) ^ 0xad90777d);
  const ours = jointCombos(base, 0, opts.slotK || 6, state.rootOptions, state.switchOptions)
    .map(c => ({ combo: c, pre: comboScore(base, 0, c) }));
  ours.sort((a, b) => b.pre - a.pre);

  // The foe's likely joint replies, weighted by how attractive the policy finds them.
  const theirsAll = jointCombos(base, 1, opts.foeK || 5).map((c) => ({ combo: c, pre: comboScore(base, 1, c) }));
  theirsAll.sort((a, b) => b.pre - a.pre);
  const changes = [new Map(), new Map()];
  for (const {combo} of [...ours, ...theirsAll]) {
    for (const option of combo) {
      const change = option.conditional?.change;
      if (change?.into) changes[change.into.side.n].set(change.slot + '/' + change.into.position, change);
    }
  }
  const cand = shortlist(ours, opts.maxOurs || 48, base.p1, [...changes[0].values()]);
  const theirs = shortlist(theirsAll, opts.maxTheirs || 16, base.p2, [...changes[1].values()],
    ours.length ? opts.foeSwitchSlots ?? 4 : 0, ours, probeDeadline);
  const mx = theirs.length ? theirs[0].pre : 0;
  let tot = 0;
  for (const t of theirs) {
    t.w = Math.exp((t.pre - mx) / REPLY_TEMPERATURE);
    tot += t.w;
  }
  for (const t of theirs) t.w /= tot || 1;
  if (!theirs.length) theirs.push({ combo: [{ kind: 'pass', str: 'pass' }, { kind: 'pass', str: 'pass' }], w: 1 });

  const sampleOrders = state.pendingMoves?.some(order => !order.move);
  const baseStr = sampleOrders ? null : snapshot(base);
  const nextHP = opponentHPSampler(opponentHPRanges, state.seed || 12345);
  const nextSample = () => ({hp: nextHP(), targets: sampleTargets(uncertainTargets, targetRng),
    hitSeed: Math.floor(hitRng() * 0x100000000)});
  const sleepers = [];
  if (!sampleOrders) state.sides.forEach((side, s) => side.mons.forEach((mon, i) => {
    if (mon.status === 'slp' && !mon.fainted && (!mon.sleepTime || mon.sleepTime.min < mon.sleepTime.max)) {
      sleepers.push({s, i, bounds: mon.sleepTime});
    }
  }));
  const depth = opts.depth || 6;
  const pickReply = () => {
    let r = rng();
    for (let j = 0; j < theirs.length; j++) {
      r -= theirs[j].w;
      if (r <= 0) return j;
    }
    return theirs.length - 1;
  };
  const play = (combo, j, sample) => {
    const c = sampleOrders ? restoreBattle(state, Math.floor(rng() * 0x100000000), sample).battle : clone(baseStr, sample.hp);
    if (!sampleOrders) {
      resampleHits(c, state, paths, uncertainHits, mulberry(sample.hitSeed));
      applyTargets(c, sample.targets);
    }
    for (const {s, i, bounds} of sleepers) sampleSleep(c.sides[s].pokemon[i], bounds, rng);
    c.prng = new PRNG([Math.floor(rng() * 65535), Math.floor(rng() * 65535), Math.floor(rng() * 65535), Math.floor(rng() * 65535)]);
    try {
      if (!step(c, joinFor(c, 0, combo), joinFor(c, 1, theirs[j].combo))) return null;
      return playOut(c, rng, depth - 1, 9);
    } finally {
      c.destroy();
    }
  };

  // Evaluate a switch-dependent attack against both staying in and the relevant switch before elimination.
  const stay = theirs.findIndex(t => t.combo.every(o => o.kind !== 'switch'));
  const screening = new Map();
  for (const {combo} of ours) {
    const replies = new Set();
    for (const option of combo) {
      const change = option.conditional?.change;
      if (change?.into?.side !== base.p2) continue;
      const index = theirs.findIndex(t => matchesSwitch(t.combo, change));
      if (index >= 0) replies.add(index);
    }
    if (replies.size) screening.set(joinChoice(combo), [...(stay >= 0 ? [stay] : []), ...replies]);
  }
  return {base, cand, theirs, pickReply, nextSample, play, screening, ownChanges: [...changes[0].values()]};
}

function sharedPlans(worlds, limit) {
  if (worlds.length === 1) return worlds[0].cand;
  const plans = new Map();
  for (const {base, cand, weight, ownChanges} of worlds) {
    cand.forEach((plan, rank) => {
      const key = joinChoice(plan.combo);
      if (!plans.has(key)) plans.set(key, {combo: plan.combo, priority: 0, covers: new Set()});
      const shared = plans.get(key);
      shared.priority += weight * (1 - rank / cand.length);
      // A move can be useful only against an alternate roster's switch-in. Keep its
      // representative when combining the local shortlists, along with a required ally switch.
      plan.combo.forEach((o, slot) => {
        if (!o.conditional) return;
        const change = o.conditional.change;
        if (change?.into?.side !== base.p1 || matchesSwitch(plan.combo, change)) shared.covers.add(slot + '/' + o.str);
      });
      if (ownChanges.length && plan.combo.every(o => o.kind !== 'switch')) shared.covers.add('stay');
      for (const change of ownChanges) {
        if (matchesSwitch(plan.combo, change)) shared.covers.add(change.slot + '/switch ' + change.into.position);
      }
    });
  }
  const ranked = [...plans.values()].sort((a, b) => b.priority - a.priority);
  if (ranked.length <= limit) return ranked;
  const selected = new Set([ranked[0]]);
  const covered = new Set(ranked[0].covers);
  for (const plan of ranked) {
    if (selected.size >= limit) break;
    if ([...plan.covers].some(key => !covered.has(key))) {
      selected.add(plan);
      for (const key of plan.covers) covered.add(key);
    }
  }
  for (const plan of ranked) {
    if (selected.size >= limit) break;
    selected.add(plan);
  }
  return ranked.filter(p => selected.has(p));
}

function searchFromBattle(state, root, budgetMs, opts, t0) {
  const benches = state.opponentBenches?.length > 1 ? state.opponentBenches : [{weight: 1}];
  const original = state.sides[1].mons;
  const known = original.filter(mon => mon.rosterSource !== 'preview_guess');
  const reviewed = new Map(original.map(mon => [mon.species, mon]));
  const worlds = [];
  const extraRoots = [];
  const now = Date.now();
  const forecastEnd = budgetMs < 0 ? Infinity : now + Math.max(0, t0 + budgetMs - now) / 4;
  try {
    for (const [i, bench] of benches.entries()) {
      let board = state;
      let loaded = root;
      if (i) {
        // Shared observations, review corrections and history references retain their positions.
        // Only never-revealed Pokémon at the end of the opponent's roster are substituted.
        const mons = [...known, ...bench.reserves.map(m => reviewed.get(m.species) || m)];
        board = {...state, sides: [state.sides[0], {...state.sides[1], mons}]};
        loaded = restoreBattle(board, state.seed || 12345);
        extraRoots.push(loaded.battle);
      }
      const start = Date.now();
      const probeDeadline = start + (forecastEnd - start) / (benches.length - i);
      worlds.push({...searchWorld(board, loaded, opts, probeDeadline), weight: bench.weight,
        rollouts: 0, credit: 0, replyIndex: 0});
    }
    return searchAcrossWorlds(worlds, budgetMs, opts, t0);
  } finally {
    for (const battle of extraRoots) battle.destroy();
  }
}

function searchAcrossWorlds(worlds, budgetMs, opts, t0) {
  const cand = sharedPlans(worlds, opts.maxOurs || 48);
  if (!cand.length) return {ranked: [], rollouts: 0, ms: Date.now() - t0};
  const timeLeft = () => budgetMs - (Date.now() - t0);
  for (const w of worlds) {
    w.stats = cand.map(() => w.theirs.map(() => ({sum: 0, n: 0})));
    w.screen = cand.map(c => w.screening.get(joinChoice(c.combo)) || []);
  }
  const roll = (w, i, j, sample) => {
    const value = w.play(cand[i].combo, j, sample);
    if (value === null) return;
    w.rollouts++;
    w.stats[i][j].sum += value;
    w.stats[i][j].n++;
  };
  // The opponent chooses a reply within its actual team. Average both the mean and the
  // worst reply over team probabilities; an unlikely reserve is not a freely chosen counter.
  const score = i => {
    let mix = 0, worst = 0, n = 0, coveredWeight = 0;
    for (const w of worlds) {
      let mean = 0, seen = 0, low = 1;
      w.stats[i].forEach((s, j) => {
        if (!s.n) return;
        const value = (s.sum + 1) / (s.n + 2);
        mean += w.theirs[j].w * value;
        seen += w.theirs[j].w;
        low = Math.min(low, value);
        n += s.n;
      });
      mix += w.weight * (seen ? mean / seen : 0.5);
      worst += w.weight * (seen ? low : 0.5);
      if (seen) coveredWeight += w.weight;
    }
    const risk = opts.worstWeight ?? 0.5;
    return {mix, worst, value: (1 - risk) * mix + risk * worst, n, coveredWeight};
  };
  const screenRounds = Math.max(2, ...worlds.flatMap(w => w.screen.map(s => s.length)));
  for (let rep = 0; rep < screenRounds && timeLeft() > 0; rep++) {
    const samples = worlds.map(w => w.nextSample());
    for (let i = 0; i < cand.length && timeLeft() > 0; i++) {
      for (const [k, w] of worlds.entries()) {
        if (timeLeft() <= 0) break;
        if (rep < 2 || rep < w.screen[i].length) roll(w, i, w.screen[i][rep] ?? w.pickReply(), samples[k]);
      }
    }
  }
  // Use one finalist list and one clock. Smooth weighted round robin assigns the same
  // roster/reply schedule to each finalist without multiplying the live time budget.
  const bestPlans = indices => indices.map(i => ({i, s: score(i)}))
    .sort((a, b) => b.s.coveredWeight - a.s.coveredWeight || b.s.value - a.s.value);
  let alive = bestPlans(cand.map((_, i) => i)).slice(0, opts.finalists || 12).map(r => r.i);
  let rounds = 0;
  const width = Math.max(...worlds.map(w => w.theirs.length));
  while (timeLeft() > 0 && alive.length) {
    rounds++;
    const samples = worlds.map(w => w.nextSample());
    const schedule = [];
    for (let k = 0; k < width; k++) {
      for (const w of worlds) w.credit += w.weight;
      const index = worlds.reduce((best, w, i) => w.credit > worlds[best].credit ? i : best, 0);
      const w = worlds[index];
      w.credit -= 1;
      schedule.push([w, w.replyIndex++ % w.theirs.length, samples[index]]);
    }
    for (const i of alive) {
      for (const [w, j, sample] of schedule) {
        if (timeLeft() <= 0) break;
        roll(w, i, j, sample);
      }
    }
    if (rounds >= 3 && alive.length > 4) {
      alive = bestPlans(alive).slice(0, Math.max(4, Math.ceil(alive.length * 0.6))).map(r => r.i);
    }
  }

  // Only the finalists are ranked: a screened-out plan has two samples, and the shrinkage toward an even game
  // makes two losses (0.33) look better than twenty (0.05), which ranked untested plans first in lost positions.
  const base = worlds[0].base;
  const ranked = bestPlans(alive)
    .filter((r, _, all) => r.s.n > 0 && r.s.coveredWeight === all[0].s.coveredWeight)
    .filter((r, _, all) => r.s.n >= 0.5 * Math.max(...all.map((x) => x.s.n)))
    .sort((a, b) => b.s.value - a.s.value)
    .map((r) => ({
      choice: joinChoice(cand[r.i].combo),
      slots: describe(base, 0, cand[r.i].combo),
      value: r.s.value,
      mix: r.s.mix,
      worst: r.s.worst,
      samples: r.s.n,
      ...(worlds.length > 1 && {samplesByBench: worlds.map(w => w.stats[r.i].reduce((n, s) => n + s.n, 0))}),
    }));
  const result = {ranked, rollouts: worlds.reduce((n, w) => n + w.rollouts, 0), failed: STEP_ERRORS.n,
    firstError: STEP_ERRORS.first, ms: Date.now() - t0, rounds,
    theirs: worlds[0].theirs.map(t => ({choice: joinChoice(t.combo), w: t.w, pre: t.pre}))};
  result.opponentScenarios = worlds.map(w => ({weight: w.weight, rollouts: w.rollouts,
    team: w.base.p2.pokemon.map(p => p.species.id),
    replies: w.theirs.map(t => ({slots: describe(w.base, 1, t.combo), w: t.w}))}));
  return result;
}


// ---------------------------------------------------------------------------------------------
// Team Preview: play each candidate lineup of ours against the foe's likely lineups.
// req = { ours: [[mon x4]], theirs: [{mons:[mon x4], w}], rolls, depth, ms }; a mon is { set }.
function simulateLineup(ours, theirs, seed, depth) {
  let battle;
  try {
    battle = startBattle(ours, theirs, seed);
    return playOut(battle, mulberry(seed ^ 0x9e3779b9), depth, 45);
  } catch {
    return null;
  } finally {
    if (battle) battle.destroy();
  }
}

// Each opening keeps its predicted probability, even if the clock cuts a sweep short.
function scoreLineupOpenings(cells, opponents) {
  const openings = [];
  let weightedSum = 0, mass = 0, missing = false;
  for (const [j, {w}] of opponents.entries()) {
    if (!(w > 0)) continue;
    const cell = cells[j];
    if (!cell.count) {
      missing = true;
      continue;
    }
    const value = cell.sum / cell.count;
    openings.push({value, w});
    weightedSum += w * value;
    mass += w;
  }
  const mean = mass ? weightedSum / mass : 0.5;
  if (missing || !mass) return {mean, worstOpening: null, lowerQuarter: null};

  openings.sort((a, b) => a.value - b.value);
  const quarter = 0.25 * mass;
  let remaining = quarter, tailSum = 0;
  for (const {value, w} of openings) {
    const included = Math.min(w, remaining);
    tailSum += included * value;
    remaining -= included;
    if (remaining <= 0) break;
  }
  return {mean, worstOpening: openings[0].value, lowerQuarter: tailSum / quarter};
}

function evalLineups(req, now = Date.now) {
  const t0 = now();
  const budget = req.ms || 6000;
  const n = req.ours.length;
  const worst = new Array(n).fill(1);
  const byOpening = req.ours.map(() => req.theirs.map(() => ({sum: 0, count: 0})));
  let rolls = 0, coveredMatchups = 0;
  const rounds = req.rolls || 3;
  simulations: for (let r = 0; r < rounds; r++) {
    for (let j = 0; j < req.theirs.length; j++) {
      for (let i = 0; i < n; i++) {
        if (now() - t0 > budget) break simulations;
        const seed = 1000 + r * 977 + i * 131 + j * 17;
        const v = simulateLineup(req.ours[i], req.theirs[j].mons, seed, req.depth || 14);
        if (v === null || v === undefined) continue;
        rolls++;
        const cell = byOpening[i][j];
        if (!cell.count) coveredMatchups++;
        cell.sum += v;
        cell.count++;
        worst[i] = Math.min(worst[i], v);
      }
    }
  }
  const scores = byOpening.map(cells => scoreLineupOpenings(cells, req.theirs));
  return {
    values: scores.map(s => s.mean),
    worstOpening: scores.map(s => s.worstOpening),
    lowerQuarter: scores.map(s => s.lowerQuarter),
    worst,
    rollouts: rolls,
    coveredMatchups,
    ms: now() - t0,
  };
}

module.exports = { evalLineups, scoreLineupOpenings, simulateLineup, startBattle, build, prepareSearch, search, clone, slotOptions, jointCombos, policyChoice, joinChoice, evaluate, refreshRequest };
