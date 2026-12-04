'use strict';

// Gen 9's public HP bar rounds up and reserves 100 for full HP.
function publicRange(percent, maxhp) {
  if (percent === 0) return {min: 0, max: 0};
  if (percent === 100) return {min: maxhp, max: maxhp};
  const min = Math.floor((percent - 1) * maxhp / 100) + 1;
  const max = percent === 99 ? maxhp - 1 : Math.floor(percent * maxhp / 100);
  return Number.isInteger(percent) && percent >= 1 && percent <= 99 && min <= max ? {min, max} : null;
}

function opponentHPRange(percent, maxhp) {
  const range = publicRange(percent, maxhp);
  if (!range) throw new RangeError(`No HP out of ${maxhp} displays as ${percent}%`);
  return range;
}

function healthPath(mon, maxhp, ours, readings = mon.history?.hpReadings || []) {
  const path = [];
  for (const [value, denominator, change] of readings) {
    let range;
    if (!value || (ours && (denominator !== 100 || denominator === maxhp))) {
      range = {min: value, max: value};
    } else {
      const percent = denominator === 100 ? value :
        (value === denominator ? 100 : Math.min(99, Math.ceil(100 * value / denominator)));
      // A forme change can make an older public reading impossible at today's max HP.
      range = publicRange(percent, maxhp);
      if (!range) {
        path.push(null);
        continue;
      }
    }
    const prev = path[path.length - 1];
    const comparable = prev && (!ours || !denominator || denominator === prev.denominator);
    let step = 0;
    if (comparable && change < 0 && range.min < prev.max) {
      range.max = Math.min(range.max, prev.max - 1);
      step = -1;
    } else if (comparable && change > 0 && range.max > prev.min) {
      range.min = Math.max(range.min, prev.min + 1);
      step = 1;
    }
    path.push({...range, step, denominator});
  }
  return path;
}

function currentOpponentHPRange(mon, pokemon, path) {
  if (mon.rosterSource === 'preview_guess') return null;
  const percent = mon.fainted ? 0 : Math.round(100 * mon.hpFrac);
  const range = opponentHPRange(percent, pokemon.maxhp);
  const exit = mon.history?.regeneratorExit;
  const last = exit?.length ? healthPath(mon, pokemon.maxhp, false, exit).at(-1) : path.at(-1);
  const before = last && last.min >= range.min && last.max <= range.max ? last : range;
  const heal = exit?.length && percent ? Math.floor(pokemon.baseMaxhp / 3) : 0;
  return {min: Math.min(pokemon.maxhp, before.min + heal), max: Math.min(pokemon.maxhp, before.max + heal)};
}

// Pick a compatible history working backwards from this rollout's actual HP.
// A later heal can leave current HP exact while earlier damage still has multiple possible values.
function healthValues(path, hp, rng) {
  const values = new Array(path.length);
  for (let i = path.length - 1; i >= 0; i--) {
    if (!path[i]) continue;
    let {min, max} = path[i];
    if (path[i + 1]?.step < 0) min = Math.max(min, values[i + 1] + 1);
    if (path[i + 1]?.step > 0) max = Math.min(max, values[i + 1] - 1);
    if (i === path.length - 1 && hp >= min && hp <= max) values[i] = hp;
    else if (rng && min < max) values[i] = min + Math.floor(rng() * (max - min + 1));
    else values[i] = Math.floor((min + max) / 2);
  }
  return values;
}

function nativeRoster(b, state) {
  const roster = new Map();
  state.sides.forEach((side, s) => side.mons.forEach((mon, i) => roster.set(mon.key, b.sides[s].pokemon[i])));
  return roster;
}

function restoreHits(p, history, path, roster, rng) {
  const hp = healthValues(path, p.hp, rng);
  if (history.hurtAt !== undefined) p.hurtThisTurn = hp[history.hurtAt] ?? null;
  p.attackedBy = [];
  for (const hit of history.attackedBy || []) {
    const source = roster.get(hit.source);
    if (!source) continue;
    let damageValue = true; // A successful status move can also produce a gotAttacked event.
    if (hit.after !== undefined) {
      damageValue = path[hit.after]?.step < 0 ? hp[hit.after - 1] - hp[hit.after] : undefined;
    }
    p.attackedBy.push({source, slot: source.side.id + hit.slot, move: hit.move, thisTurn: hit.thisTurn,
      damageValue, damage: typeof damageValue === 'number' ? damageValue : 0});
  }
}

const FIELDS = ['previouslySwitchedIn', 'timesAttacked', 'ateBerry', 'lastItem', 'usedItemThisTurn',
  'moveThisTurn', 'moveThisTurnResult', 'moveLastTurnResult', 'lastMoveTargetLoc', 'newlySwitched',
  'statsRaisedThisTurn', 'statsLoweredThisTurn'];

function executedMove(b, record) {
  if (!record) return null;
  const move = b.dex.getActiveMove(record.id);
  if (record.type) move.type = record.type;
  return move;
}

function restoreHistory(b, state, paths, hitRng) {
  const roster = nativeRoster(b, state);
  const uncertainTargets = [];
  const uncertainHits = [];
  b.lastMove = executedMove(b, state.lastMove);
  b.lastSuccessfulMoveThisTurn = state.lastSuccessfulMoveThisTurn ?? null;
  state.sides.forEach((spec, s) => {
    const side = b.sides[s], faint = spec.faintHistory;
    if (faint) {
      // A truncated protocol can start after an already observed KO.
      side.totalFainted = Math.min(100, Math.max(side.totalFainted, faint.total));
      side.faintedThisTurn = roster.get(faint.thisTurn) || null;
      side.faintedLastTurn = roster.get(faint.lastTurn) || null;
    }
    spec.mons.forEach((mon, i) => {
      const p = side.pokemon[i], history = mon.history;
      if (!history) return;
      p.lastMoveUsed = executedMove(b, history.lastMoveUsed);
      for (const field of FIELDS) {
        if (field in history) p[field] = history[field];
      }
      if (history.possibleTargetLocs?.length) uncertainTargets.push({s, i, options: history.possibleTargetLocs});
      for (const slot of p.moveSlots) slot.used = history.usedMoves.includes(slot.id);
      const source = roster.get(history.statusSource);
      if (source && p.status && !p.fainted) p.statusState.source = source;
      const path = paths[s][i];
      const uncertain = s === 1 && path.some(range => range && range.min < range.max);
      if (uncertain) uncertainHits.push(i);
      restoreHits(p, history, path, roster, uncertain ? hitRng : null);
    });
  });
  return {uncertainTargets, uncertainHits};
}

function sampleTargets(uncertain, rng) {
  return uncertain.map(({s, i, options}) => ({s, i, loc: options[Math.floor(rng() * options.length)]}));
}

function applyTargets(b, targets) {
  for (const {s, i, loc} of targets) b.sides[s].pokemon[i].lastMoveTargetLoc = loc;
}

function resampleHits(b, state, paths, indices, rng) {
  if (!indices.length) return;
  const roster = nativeRoster(b, state);
  for (const i of indices) restoreHits(b.p2.pokemon[i], state.sides[1].mons[i].history, paths[1][i], roster, rng);
}

module.exports = {opponentHPRange, healthPath, currentOpponentHPRange, restoreHistory, resampleHits, sampleTargets, applyTargets};
