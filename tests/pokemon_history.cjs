'use strict';

// Generate the observation from one native seat. The comparison branch never supplies
// hidden HP, opposing orders, or serialized native history to the reconstruction.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {Battle, PRNG, extractChannelMessages} = require('@pkmn/sim');
const {build, prepareSearch} = require('../agent/pokemon/sim/engine');

const [scenario, mode] = process.argv.slice(2);
const pivot = ['counterattack', 'assurance', 'rage-fist', 'heal-after-hit', 'spread'].includes(scenario);
const ko = ['faint', 'retaliate'].includes(scenario);
const failed = ['immune', 'protected'].includes(scenario);
const regen = scenario.startsWith('regenerator');
const hiddenOrder = scenario.startsWith('hidden-');
const targetScenario = scenario.replace(/^hidden-/, '');
const encore = targetScenario.startsWith('encore-');
const retarget = encore || ['follow-me', 'fainted-target'].includes(targetScenario);
const followUp = scenario === 'assurance' ? 'Assurance' : scenario === 'rage-fist' ? 'Rage Fist' : 'Comeuppance';
const directed = followUp !== 'Comeuppance';
const card = (species, moves, extra = {}) => ({species, name: species, level: 50, gender: 'M', moves, ...extra});
const moveHistory = require('./pokemon_move_history.cjs')(scenario, card);
let ours, theirs;
if (moveHistory) {
  ({ours, theirs} = moveHistory);
} else if (regen) {
  ours = [card('Jolteon', ['Seismic Toss', 'Splash']), card('Eevee', ['Seismic Toss', 'Splash'])];
  theirs = [card('Amoonguss', ['Splash'], {ability: 'Regenerator', evs: {hp: 244}}),
    card('Weezing', ['Splash'], {ability: scenario === 'regenerator-gas' ? 'Neutralizing Gas' : 'Levitate'}),
    card('Chansey', ['Splash'])];
} else if (retarget) {
  if (encore) {
    const alternative = targetScenario === 'encore-auto' ? 'Splash' : 'Taunt';
    const dancer = targetScenario === 'encore-after-dancer';
    ours = [card('Gyarados', ['Seismic Toss', alternative, 'Protect'], {level: 16, ...(dancer && {ability: 'Dancer'})}),
      card('Jolteon', ['Instruct', 'Splash', 'Swords Dance'], {level: 24})];
    theirs = [card('Scream Tail', ['Encore', 'Splash'], {level: 21}), card('Snorlax', ['Splash'], {level: 18})];
  } else {
    ours = [card('Gyarados', ['Seismic Toss', 'Splash']), card('Jolteon', ['Quick Attack', 'Instruct', 'Splash'])];
    theirs = [targetScenario === 'follow-me' ? card('Snorlax', ['Splash']) : card('Magikarp', ['Splash'], {level: 1}),
      card('Clefairy', ['Follow Me', 'Splash']), card('Chansey', ['Splash'])];
  }
  if (hiddenOrder) [ours, theirs] = [theirs, ours];
} else if (pivot) {
  const healed = scenario === 'heal-after-hit';
  ours = [card('Mienshao', ['U-turn']), card('Umbreon', [followUp], healed ? {item: 'Sitrus Berry'} : {}), card('Audino', ['Splash'])];
  const attack = scenario === 'spread' ? 'Dazzling Gleam' : healed ? 'Super Fang' : 'Double Kick';
  theirs = [card('Jolteon', [attack], {ability: 'No Guard'}), card('Shuckle', ['Splash'])];
} else if (failed) {
  ours = [card('Tauros', ['Earth Power', 'Stomping Tantrum']), card('Audino', ['Splash'])];
  theirs = [card('Corviknight', ['Splash']), card('Shuckle', ['Protect', 'Splash'])];
} else if (ko) {
  ours = [card('Eevee', ['Quick Attack', 'Last Resort']), card('Magikarp', ['Quick Attack'], {level: 1}),
    card('Pidgeot', ['Retaliate', 'Splash'])];
  theirs = [card('Snorlax', ['Seismic Toss', 'Splash']), card('Shuckle', ['Splash'], {ability: 'Pressure'})];
} else {
  ours = [card('Azumarill', ['Belly Drum', 'Recycle', 'Belch', 'Splash'], {item: 'Sitrus Berry', evs: {hp: 4}}),
    card('Snorlax', ['Recycle', 'Splash'], {item: 'Sitrus Berry'}), card('Audino', ['Splash'])];
  theirs = [card('Arcanine', ['Will-O-Wisp', 'Splash'], {ability: 'No Guard'}), card('Weavile', ['Knock Off', 'Splash'])];
}

function checkpoint(originalTarget = 1) {
  const b = new Battle({formatid: 'gen9doublescustomgame', seed: [103, 7, 13, 27],
    p1: {name: 'us', team: ours}, p2: {name: 'them', team: theirs}});
  b.reportExactHP = false;
  b.makeChoices(ours.length === 3 ? 'team 123' : 'team 12', theirs.length === 3 ? 'team 123' : 'team 12');
  if (moveHistory) {
    moveHistory.play(b);
  } else if (regen) {
    b.makeChoices('move seismictoss 1, ' + (scenario === 'regenerator-partial' ? 'move seismictoss 1' : 'move splash'),
      'move splash, move splash');
    b.makeChoices('move splash, move splash', 'switch 3, move splash');
  } else if (encore) {
    const play = (attack, defend) => b.makeChoices(...(hiddenOrder ? [defend, attack] : [attack, defend]));
    play('move seismictoss 1, move splash', 'move splash, move splash');
    const selected = targetScenario === 'encore-auto' ? 'splash' : 'taunt ' + (hiddenOrder ? originalTarget : 2);
    const partner = {'encore-after-dancer': 'swordsdance', 'encore-after-instruct': 'instruct -1'}[targetScenario] || 'splash';
    play('move ' + selected + ', move ' + partner, 'move encore 1, move splash');
  } else if (retarget) {
    const follow = targetScenario === 'follow-me';
    const attack = 'move seismictoss ' + originalTarget + ', ' + (follow ? 'move splash' : 'move quickattack 1');
    const defend = 'move splash, ' + (follow ? 'move followme' : 'move splash');
    b.makeChoices(...(hiddenOrder ? [defend, attack] : [attack, defend]));
    if (!follow) b.makeChoices(...(hiddenOrder ? ['switch 3, pass', ''] : ['', 'switch 3, pass']));
  } else if (pivot) {
    b.makeChoices('move uturn 2, move ' + followUp.replace(' ', '') + (directed ? ' 2' : ''),
      'move ' + (scenario === 'spread' ? 'dazzlinggleam' : scenario === 'heal-after-hit' ? 'superfang 2' : 'doublekick 2') + ', move splash');
    assert.equal(b.requestState, 'switch');
  } else if (failed) {
    b.makeChoices('move earthpower ' + (scenario === 'immune' ? '1' : '2') + ', move splash', 'move splash, move protect');
  } else if (ko) {
    b.makeChoices('move quickattack 2, move quickattack 2', 'move seismictoss 2, move splash');
    assert.equal(b.p1.faintedThisTurn?.name, 'Magikarp');
    if (scenario === 'retaliate') b.makeChoices('pass, switch 3', '');
  } else {
    b.makeChoices('move bellydrum, move splash', 'move willowisp 2, move knockoff 2');
    if (scenario === 'reentry') {
      b.makeChoices('move splash, switch 3', 'move splash, move splash');
      b.makeChoices('move splash, switch 3', 'move splash, move splash');
    }
  }
  return b;
}

function observation(b) {
  const protocol = extractChannelMessages(b.log.join('\n'), [1])[1];
  function describe(p) {
    const own = p.side === b.p1;
    let hp = Number.parseInt((own ? p.getHealth().secret : p.getHealth().shared).split('/')[0]);
    if (regen && p.name === 'Amoonguss' && !p.isActive) {
      // The platform retains the last opponent bar on the bench.
      hp = parseInt(protocol.filter(line => line.startsWith('|-damage|p2a: Amoonguss|')).at(-1).split('|')[3]);
    }
    return {species: p.name, active: p.isActive, fainted: p.fainted, status: p.status, gender: p.gender,
      current_hp: hp, max_hp: own ? p.maxhp : 100, current_hp_fraction: hp / (own ? p.maxhp : 100),
      item: own ? p.item : 'unknown_item', boosts: p.isActive ? p.boosts : {}};
  }
  const team = side => Object.fromEntries(side.pokemon.map(p => [side.id + ': ' + p.name, describe(p)]));
  const active = side => side.active.map(p => p.fainted ? null : describe(p));
  const bench = b.p1.pokemon.filter(p => !p.isActive && !p.fainted).map(describe);
  return {turn: b.turn, team: team(b.p1), opponent_team: team(b.p2), active_pokemon: active(b.p1),
    opponent_active_pokemon: active(b.p2), available_switches: [bench, bench],
    force_switch: b.p1.activeRequest.forceSwitch || [false, false],
    protocol_log: protocol};
}

function fields(b) {
  const get = name => b.sides.flatMap(s => s.pokemon).find(p => p.name === name);
  if (moveHistory) return moveHistory.fields(b);
  if (regen) {
    const p = get('Amoonguss');
    assert.equal(p.maxhp, 220);
    return [p.isActive, p.hp];
  }
  if (retarget) {
    const user = get('Gyarados');
    if (encore) {
      assert.equal(user.lastMove.id, 'seismictoss');
      assert.equal(user.volatiles.encore.move, 'seismictoss');
      assert.equal(user.volatiles.encore.duration, 2);
    }
    if (!hiddenOrder) assert.equal(user.lastMoveTargetLoc, targetScenario === 'encore-auto' ? -1 : encore ? 2 : 1);
    return [user.lastMove.id, user.lastMoveTargetLoc];
  }
  if (pivot) {
    const target = get('Umbreon'), hit = target.getLastDamagedBy(true), other = get('Shuckle');
    const healed = scenario === 'heal-after-hit';
    assert.equal(target.timesAttacked, healed || scenario === 'spread' ? 1 : 2);
    assert.equal(target.hurtThisTurn, healed ? target.maxhp / 2 : target.hp);
    assert.equal(target.usedItemThisTurn, healed);
    assert.equal(hit.source, get('Jolteon'));
    assert.equal(hit.slot, 'p2a');
    assert.equal(hit.thisTurn, true);
    assert.equal(hit.move, scenario === 'spread' ? 'dazzlinggleam' : healed ? 'superfang' : 'doublekick');
    if (healed) assert.equal(hit.damage, target.maxhp / 2);
    else if (scenario === 'spread') assert.equal(hit.damage, target.maxhp - target.hp);
    else assert(hit.damage > 0 && hit.damage < target.maxhp - target.hp);
    assert.equal(other.hurtThisTurn, other.hp);
    assert.equal(b.lastSuccessfulMoveThisTurn, 'uturn');
    return [target.hp, hit.damageValue, other.hp, get('Mienshao').moveThisTurn,
      get('Mienshao').lastMoveTargetLoc, get('Mienshao').moveThisTurnResult,
      b.queue.list.filter(a => ['move', 'residual'].includes(a.choice)).map(a => [a.choice, a.pokemon?.name, a.moveid])];
  }
  if (failed) {
    const p = get('Tauros');
    assert.equal(p.moveLastTurnResult, scenario === 'immune' ? false : null);
    return p.lastMoveTargetLoc;
  }
  if (ko) {
    const fish = get('Magikarp');
    assert(fish.fainted && fish.moveSlots[0].used);
    assert.equal(fish.moveSlots[0].pp, fish.moveSlots[0].maxpp - 2);
    assert.equal(fish.hurtThisTurn, null);
    const knockout = fish.getLastDamagedBy(true);
    assert.equal(knockout.source, get('Snorlax'));
    assert.equal(knockout.damage, fish.maxhp);
    assert.equal(b.p1.totalFainted, 1);
    assert.equal((scenario === 'faint' ? b.p1.faintedThisTurn : b.p1.faintedLastTurn), fish);
    assert(get('Eevee').moveSlots.find(m => m.id === 'quickattack').used);
    return fish.moveSlots[0].pp;
  }
  const berry = get('Azumarill'), loss = get('Snorlax');
  assert.equal(berry.item, '');
  assert.equal(berry.ateBerry, true);
  assert.equal(berry.lastItem, 'sitrusberry');
  assert.equal(loss.item, '');
  assert.equal(loss.ateBerry, false);
  assert.equal(loss.lastItem, '');
  assert.equal(loss.status, 'brn');
  assert.equal(loss.statusState.source, get('Arcanine'));
  assert.equal(loss.previouslySwitchedIn, scenario === 'reentry' ? 2 : 1);
  if (scenario === 'reentry') assert(loss.moveSlots.every(m => !m.used));
  return [berry.moveSlots.find(m => m.id === 'belch').disabled, loss.hp];
}

function settle(b) {
  b.reportExactHP = false;
  const start = b.log.length;
  if (moveHistory) moveHistory.settle(b);
  else if (regen) b.makeChoices('move seismictoss 1, move splash', 'switch 3, move splash');
  else if (retarget) {
    const repeat = (encore ? 'move seismictoss 1' : 'move splash') + ', move instruct -1';
    const defend = 'move splash, move splash';
    b.makeChoices(...(hiddenOrder ? [defend, repeat] : [repeat, defend]));
  }
  else if (pivot) b.makeChoices('switch 3, pass', '');
  else if (failed) b.makeChoices('move stompingtantrum 2, move splash', 'move splash, move splash');
  else if (scenario === 'faint') b.makeChoices('pass, switch 3', '');
  else if (scenario === 'retaliate') b.makeChoices('move lastresort 1, move retaliate 1', 'move splash, move splash');
  else b.makeChoices((scenario === 'belch' ? 'move belch 1' : 'move recycle') + ', move recycle', 'move splash, move splash');
  const lines = extractChannelMessages(b.log.slice(start).join('\n'), [1])[1]
    .filter(line => !line.startsWith('|t:|'));
  if (regen) assert(lines.some(l => l.startsWith('|-damage|p2a: Amoonguss|')));
  if (scenario === 'encore-change') {
    assert.equal(lines.find(l => l.startsWith('|move|p1a: Gyarados|Seismic Toss|')),
      '|move|p1a: Gyarados|Seismic Toss|p2b: Snorlax');
  } else if (retarget && !encore && !hiddenOrder) {
    const recipient = targetScenario === 'follow-me' ? 'Snorlax' : 'Chansey';
    assert(lines.includes('|move|p1a: Gyarados|Seismic Toss|p2a: ' + recipient));
  }
  if (scenario === 'counterattack') assert(lines.some(l => l.startsWith('|-damage|p2a: Jolteon|')));
  if (pivot && directed) assert(lines.some(l => l.startsWith('|-damage|p2b: Shuckle|')));
  if (scenario === 'retaliate') assert.equal(lines.filter(l => l.startsWith('|-damage|p2a: Snorlax|')).length, 2);
  if (scenario === 'recycle' || scenario === 'reentry') {
    assert(lines.includes('|-item|p1a: Azumarill|Sitrus Berry|[from] move: Recycle'));
    assert(lines.includes('|-fail|p1b: Snorlax'));
  }
  return {lines, turn: b.turn, request: b.requestState,
    mons: b.sides.map(s => s.pokemon.map(p => [p.name, p.hp, p.status, p.item, p.ateBerry, p.lastItem,
      p.previouslySwitchedIn, p.activeTurns, p.activeMoveActions, p.timesAttacked, p.moveSlots.map(m => [m.id, m.pp, m.used])]).sort())};
}

const b = checkpoint();
if (mode === 'observe') {
  const committed = pivot ? {umbreon: {move_id: followUp.toLowerCase().replace(' ', ''), target: directed ? 2 : 0}} : moveHistory?.committed || {};
  const orders = retarget && !hiddenOrder ? {1: {gyarados: {move_id: 'seismictoss', target: 1}}} : {};
  if (encore && !hiddenOrder) {
    orders[2] = {gyarados: targetScenario === 'encore-auto' ? {move_id: 'splash'} : {move_id: 'taunt', target: 2}};
  }
  process.stdout.write(JSON.stringify({cards: [...ours, ...theirs], obs: observation(b), committed, orders}));
} else {
  const board = JSON.parse(fs.readFileSync(0, 'utf8'));
  const internalTargets = new Set();
  if (regen) {
    const prepared = prepareSearch(board, 0, {});
    const i = prepared.battle.p2.pokemon.findIndex(p => p.name === 'Amoonguss');
    const expected = scenario === 'regenerator-gas' ? [170, 171] : scenario === 'regenerator-partial' ? [192, 194] : [220, 220];
    assert.deepEqual(prepared.opponentHPRanges[i], {min: expected[0], max: expected[1]});
    prepared.battle.destroy();
  }
  for (const seed of [11, 23, 37, 53]) {
    const rebuilt = build(board, seed);
    // Compare each hidden hypothesis with a native match that submitted that command.
    const native = checkpoint(hiddenOrder ? rebuilt.p2.active[0].lastMoveTargetLoc : 1);
    if (hiddenOrder) {
      const visible = battle => observation(battle).protocol_log.filter(line => !line.startsWith('|t:|'));
      assert.deepEqual(visible(native), visible(b));
      internalTargets.add(rebuilt.p2.active[0].lastMoveTargetLoc);
    }
    if (scenario === 'spread') {
      const options = board.sides[1].mons[0].history.possibleTargetLocs;
      assert.deepEqual(options, [1, 2]);
      assert(options.includes(native.p2.active[0].lastMoveTargetLoc));
      internalTargets.add(rebuilt.p2.active[0].lastMoveTargetLoc);
    }
    assert.deepEqual(fields(rebuilt), fields(native));
    const counters = battle => battle.sides.map(s => s.pokemon.map(p => [p.name, p.activeTurns, p.activeMoveActions]).sort());
    assert.deepEqual(counters(rebuilt), counters(native));
    native.prng = new PRNG([43, 19, 5, seed]);
    rebuilt.prng = new PRNG([43, 19, 5, seed]);
    assert.deepEqual(settle(rebuilt), settle(native));
    native.destroy();
    rebuilt.destroy();
  }
  if (scenario === 'spread') assert.deepEqual([...internalTargets].sort(), [1, 2]);
  if (hiddenOrder) {
    const expected = encore || targetScenario === 'follow-me' ? [-2, 1, 2] : [1, 2];
    assert.deepEqual([...internalTargets].sort(), expected);
    assert.deepEqual(board.sides[1].mons[0].history.possibleTargetLocs, expected);
  }
}
b.destroy();
