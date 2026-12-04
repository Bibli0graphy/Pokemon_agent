'use strict';

const assert = require('node:assert/strict');

function flinchScenario(name, card) {
  const alreadyMoved = name === 'flinch-after-action';
  const chance = name === 'flinch-confirmed-secondary';
  return {
    ours: [card('Vaporeon', ['Splash', 'Parting Shot'], {level: 15}), card('Shuckle', ['Splash', 'Instruct']),
      card('Chansey', ['Splash'], {gender: 'F'})],
    theirs: [card('Jolteon', ['Quick Attack', 'Helping Hand', 'Splash'], {level: 20}), card('Snorlax', ['Splash']),
      card('Weavile', ['Fake Out', 'Headbutt', 'Splash'], {level: chance ? 25 : 15})],
    committed: {shuckle: {move_id: 'instruct', target: 1}},
    play(b) {
      b.makeChoices('move splash, move splash', 'move quickattack 1, switch 3');
      // Headbutt rolls its secondary here. The only flinch evidence before the pivot is the cant event.
      if (chance) b.prng.setSeed('103,7,3,27');
      const beforePivot = alreadyMoved ? 'move helpinghand -2' : chance ? 'move splash' : 'move quickattack 1';
      b.makeChoices('move partingshot 2, move instruct 1', beforePivot + (chance ? ', move headbutt -1' : ', move fakeout -1'));
    },
    fields(b) {
      const target = b.p2.active[0];
      assert.equal(b.requestState, 'switch');
      assert.equal(target.volatiles.flinch?.duration, 1);
      assert.equal(target.lastMoveUsed.id, alreadyMoved ? 'helpinghand' : 'quickattack');
      return [target.moveThisTurnResult, b.lastMove.id];
    },
    settle(b) {
      const start = b.log.length;
      b.makeChoices('switch 3, pass', '');
      assert(b.log.slice(start).includes('|cant|p2a: Jolteon|flinch'));
      assert(!b.p2.active[0].volatiles.flinch);
      b.makeChoices('move splash, move splash', 'move quickattack 1, move splash');
      assert(b.log.slice(start).includes('|move|p2a: Jolteon|Quick Attack|p1a: Chansey'));
    },
  };
}

function lastMoveScenario(name, card) {
  const conversion = name.startsWith('conversion-');
  const pixilate = name === 'conversion-pixilate';
  const called = name === 'copycat-called';
  const move = pixilate ? 'hypervoice' : 'weatherball';
  return {
    ours: [card('Jolteon', ['Splash', 'Copycat', 'Conversion 2']),
      card('Snorlax', ['Weather Ball', 'Hyper Voice', 'Copycat', 'Splash'],
        {ability: pixilate ? 'Pixilate' : '', item: conversion ? '' : 'Lagging Tail'})],
    theirs: [card('Pelipper', ['Protect', 'Splash'], {ability: 'Drizzle', level: 30}),
      card('Shuckle', ['Weather Ball', 'Sunny Day', 'Splash'])],
    play(b) {
      const hit = called ? 'move copycat' : pixilate ? 'move hypervoice' : 'move weatherball 1';
      const other = called ? 'move weatherball 1' : conversion ? 'move sunnyday' : 'move splash';
      b.makeChoices('move splash, ' + hit, 'move protect, ' + other);
    },
    fields(b) {
      const user = b.p1.active[1];
      assert.equal(user.lastMove.id, called ? 'copycat' : move);
      assert.equal(user.lastMoveUsed.id, move);
      assert.equal(user.lastMoveUsed.type, pixilate ? 'Fairy' : 'Water');
      assert.equal(b.lastMove.id, conversion ? 'sunnyday' : move);
      if (conversion) assert.equal(b.field.weather, 'sunnyday');
      return [b.lastMove.type, user.moveLastTurnResult];
    },
    settle(b) {
      const start = b.log.length;
      b.makeChoices((conversion ? 'move conversion2 -2' : 'move copycat') + ', move splash', 'move splash, move splash');
      const lines = b.log.slice(start);
      if (conversion) {
        const type = b.p1.active[0].getTypes()[0];
        assert(lines.includes('|-start|p1a: Jolteon|typechange|' + type));
        assert.equal(b.dex.types.get(type).damageTaken[pixilate ? 'Fairy' : 'Water'], 2);
      } else {
        assert(lines.some(l => l.startsWith('|move|p1a: Jolteon|Weather Ball|') && l.endsWith('[from] move: Copycat')));
        assert(lines.some(l => l.startsWith('|-damage|p2')));
      }
    },
  };
}

function knockoutScenario(name, card) {
  const contact = name.startsWith('contact-');
  const ability = {'contact-roughskin': 'Rough Skin', 'contact-ironbarbs': 'Iron Barbs', 'contact-aftermath': 'Aftermath'}[name];
  return {
    ours: [card('Eevee', ['Quick Attack', 'Shadow Sneak', 'Double-Edge', 'Splash'], {level: 1, item: name === 'ko-lifeorb' ? 'Life Orb' : ''}),
      card('Chansey', ['Splash']), card('Audino', ['Splash'])],
    theirs: [card(name === 'contact-aftermath' ? 'Shedinja' : 'Garchomp', ['Splash'],
      {level: 20, ability: ability || 'Sand Veil', item: name === 'contact-helmet' ? 'Rocky Helmet' : ''}),
      card('Weavile', ['False Swipe', 'Seismic Toss', 'Splash'])],
    play(b) {
      b.makeChoices('move splash, move splash', 'move splash, move falseswipe 1');
      assert.equal(b.p1.active[0].hp, 1);
      const attack = name === 'ko-recoil' ? 'doubleedge' : name === 'contact-aftermath' ? 'shadowsneak' : 'quickattack';
      b.makeChoices('move ' + attack + ' 1, move splash', 'move splash, ' + (name === 'ko-incoming' ? 'move seismictoss 1' : 'move splash'));
    },
    fields(b) {
      const user = b.p1.active[0];
      assert(user.fainted && user.hp === 0);
      assert.equal(user.lastMoveUsed, null);
      assert.equal(user.moveThisTurn, '');
      assert.equal(user.moveThisTurnResult, contact ? true : undefined);
      return [b.requestState, b.lastMove.id];
    },
    settle(b) {
      const user = b.p1.active[0];
      b.makeChoices('switch 3, pass', '');
      assert.equal(user.moveThisTurnResult, contact ? true : undefined);
    },
  };
}

function unburdenScenario(name, card) {
  const gas = name === 'unburden-gas', suppressed = name === 'unburden-gas-after';
  const reentry = name === 'unburden-reentry', regain = name === 'unburden-recycle';
  const acid = name === 'unburden-gastroacid', swap = name === 'unburden-ability-swap';
  const trick = name === 'unburden-item-swap';
  const partner = card('Shuckle', ['Splash']);
  const weezing = card('Weezing', ['Splash'], {ability: 'Neutralizing Gas'});
  return {
    ours: [card('Sneasler', ['Belly Drum', 'Recycle', 'Splash'],
      {ability: 'Unburden', item: 'Sitrus Berry', evs: {hp: 4}}), card('Slowpoke', ['Splash']), card('Chansey', ['Splash'])],
    theirs: [card('Jolteon', ['Splash', 'Knock Off', 'Gastro Acid', swap ? 'Skill Swap' : 'Trick'],
      {ability: 'Volt Absorb', item: trick ? 'Lum Berry' : ''}), ...(gas ? [weezing, partner] : [partner, weezing])],
    play(b) {
      const knock = name === 'unburden-knockoff';
      const opening = knock ? 'move knockoff 1' : trick ? 'move trick 1' : 'move splash';
      b.makeChoices(knock || trick ? 'move splash, move splash' : 'move bellydrum, move splash', opening + ', move splash');
      if (gas || suppressed) b.makeChoices('move splash, move splash', 'move splash, switch 3');
      if (acid || swap) b.makeChoices('move splash, move splash', (acid ? 'move gastroacid 1' : 'move skillswap 1') + ', move splash');
      if (regain) b.makeChoices('move recycle, move splash', 'move splash, move splash');
      if (reentry) {
        b.makeChoices('switch 3, move splash', 'move splash, move splash');
        b.makeChoices('switch 3, move splash', 'move splash, move splash');
      }
    },
    fields(b) {
      const p = b.p1.active[0];
      assert.equal(p.item, trick ? 'lumberry' : regain ? 'sitrusberry' : '');
      assert.equal(p.ability, swap ? 'voltabsorb' : 'unburden');
      assert.equal(!!p.volatiles.gastroacid, acid);
      assert.equal(!!p.volatiles.unburden, !gas && !reentry && !acid && !swap);
      const fast = !!p.volatiles.unburden && !p.item && !suppressed;
      assert.equal(p.getStat('spe'), p.storedStats.spe * (fast ? 2 : 1));
      return [p.speed, p.hp, p.item];
    },
    settle(b) {
      if (suppressed) b.makeChoices('move splash, move splash', 'move splash, switch 3');
      const start = b.log.length;
      b.makeChoices('move splash, move splash', 'move splash, move splash');
      const first = b.log.slice(start).find(l => l.startsWith('|move|'));
      const fast = ['unburden-berry', 'unburden-knockoff', 'unburden-gas-after'].includes(name);
      assert(first.includes(fast ? ': Sneasler|Splash' : ': Jolteon|Splash'));
    },
  };
}

function balloonScenario(name, card) {
  const fling = name === 'balloon-fling', berry = name === 'balloon-after-berry';
  const substitute = name === 'balloon-substitute';
  const opening = {'balloon-fling': 'Fling', 'balloon-after-berry': 'Belly Drum', 'balloon-substitute': 'Substitute',
    'balloon-pop': 'Splash'}[name];
  return {
    ours: [card('Hitmonlee', [opening, 'Recycle'],
      {ability: 'Unburden', item: berry ? 'Sitrus Berry' : 'Air Balloon', evs: {hp: 4}}),
      berry ? card('Florges', ['Teleport'], {ability: 'Symbiosis', item: 'Air Balloon'}) : card('Slowpoke', ['Teleport']),
      card('Chansey', ['Splash'], {gender: 'F'})],
    theirs: [card('Shuckle', ['Seismic Toss', 'Splash'], {level: substitute ? 35 : 15}), card('Eevee', ['Splash'])],
    play(b) {
      const move = opening.toLowerCase().replace(' ', '') + (fling ? ' 1' : '');
      b.makeChoices('move ' + move + ', move teleport', (fling ? 'move splash' : 'move seismictoss 1') + ', move splash');
      const itemLoss = '|-enditem|p1a: Hitmonlee|Air Balloon';
      assert(b.log.includes(fling ? itemLoss + '|[from] move: Fling' : itemLoss));
    },
    fields(b) {
      const p = b.p1.active[0];
      assert.equal(b.requestState, 'switch');
      assert.equal(p.item, '');
      assert.equal(p.lastItem, fling ? 'airballoon' : berry ? 'sitrusberry' : '');
      assert.equal(p.usedItemThisTurn, fling || berry);
      assert.equal(p.isGrounded(), true);
      return p.getStat('spe');
    },
    settle(b) {
      b.makeChoices('pass, switch 3', '');
      const start = b.log.length, p = b.p1.active[0];
      b.makeChoices('move recycle, move splash', 'move splash, move splash');
      const item = fling ? 'Air Balloon' : 'Sitrus Berry';
      assert(b.log.slice(start).includes(fling || berry ? '|-item|p1a: Hitmonlee|' + item + '|[from] move: Recycle' :
        '|-fail|p1a: Hitmonlee'));
      assert.equal(!!p.isGrounded(), !fling);
    },
  };
}

function magicBounceScenario(name, card) {
  const spread = name.startsWith('bounce-leer'), twice = name === 'bounce-leer-twice';
  const move = spread ? 'Leer' : {'bounce-encore': 'Encore', 'bounce-spikes': 'Spikes', 'bounce-taunt': 'Taunt',
    'bounce-heal-pulse': 'Heal Pulse', 'bounce-block': 'Block'}[name];
  return {
    ours: [card('Whimsicott', [move, 'Stomping Tantrum'], {ability: 'Infiltrator', level: 22}), card('Slowpoke', ['Splash'])],
    theirs: [card('Hatterene', ['Splash'], {ability: 'Magic Bounce', level: 100}),
      card('Espeon', ['Splash'], {ability: twice ? 'Magic Bounce' : 'Synchronize'})],
    play(b) {
      const target = spread || move === 'Spikes' ? '' : ' 1';
      b.makeChoices('move ' + move.toLowerCase().replace(' ', '') + target + ', move splash', 'move splash, move splash');
      assert.equal(b.log.filter(l => l.includes('[from] ability: Magic Bounce')).length, twice ? 2 : 1);
    },
    fields(b) {
      const user = b.p1.active[0], target = b.p2.active[1], hitOtherFoe = spread && !twice;
      assert.equal(user.moveLastTurnResult, hitOtherFoe);
      assert.equal(b.p2.active[0].moveLastTurnResult, move !== 'Encore');
      if (twice) assert.equal(target.moveLastTurnResult, true);
      const hit = b.dex.getActiveMove('stompingtantrum');
      assert.equal(hit.basePowerCallback.call(b, user, target, hit), hitOtherFoe ? 75 : 150);
    },
    settle(b) {
      const target = b.p2.active[1], hp = target.hp;
      b.makeChoices('move stompingtantrum 2, move splash', 'move splash, move splash');
      assert(target.hp < hp);
    },
  };
}

function reflectedPartingShotScenario(card) {
  return {
    ours: [card('Hatterene', ['Splash'], {level: 100, ability: 'Magic Bounce', gender: 'F'}), card('Jolteon', ['Splash']),
      card('Chansey', ['Splash'], {gender: 'F'})],
    theirs: [card('Whimsicott', ['Parting Shot', 'Stomping Tantrum'], {level: 22, ability: 'Infiltrator'}),
      card('Espeon', ['Splash'])],
    play(b) {
      b.makeChoices('move splash, move splash', 'move partingshot 1, move splash');
    },
    fields(b) {
      assert.equal(b.requestState, 'switch');
      assert.equal(b.p1.active[0].moveThisTurnResult, true);
      assert.equal(b.p2.active[0].moveThisTurnResult, false);
      assert.equal(b.lastSuccessfulMoveThisTurn, null);
    },
    settle(b) {
      b.makeChoices('switch 3, pass', '');
      const target = b.p1.active[0], hp = target.hp;
      b.makeChoices('move splash, move splash', 'move stompingtantrum 1, move splash');
      assert(target.hp < hp);
    },
  };
}

function entryCountersScenario(card) {
  return {
    ours: [card('Hitmontop', ['Fake Out', 'Splash'], {level: 16}), card('Magikarp', ['Quick Attack', 'Splash'], {level: 1}),
      card('Chansey', ['Splash'])],
    theirs: [card('Jolteon', ['Seismic Toss', 'Splash'], {level: 25}), card('Shuckle', ['Splash'])],
    play(b) {
      b.makeChoices('move fakeout 1, move splash', 'move splash, move splash');
      b.makeChoices('switch 3, move quickattack 1', 'move seismictoss 2, move splash');
    },
    fields(b) {
      const get = id => b.p1.pokemon.find(p => p.species.id === id);
      const counts = id => [get(id).activeTurns, get(id).activeMoveActions];
      assert.equal(b.requestState, 'switch');
      assert.deepEqual(counts('hitmontop'), [2, 1]);
      assert.deepEqual(counts('magikarp'), [2, 2]);
      assert.deepEqual(counts('chansey'), [0, 0]);
    },
    settle(b) {
      b.makeChoices('pass, switch 3', '');
      const mon = b.p1.active[1];
      assert.deepEqual([mon.species.id, mon.activeTurns, mon.activeMoveActions], ['hitmontop', 1, 0]);
      const start = b.log.length;
      b.makeChoices('move splash, move fakeout 1', 'move splash, move splash');
      assert(b.log.slice(start).includes('|cant|p2a: Jolteon|flinch'));
    },
  };
}

module.exports = function moveHistoryScenario(name, card) {
  if (name.startsWith('flinch-')) return flinchScenario(name, card);
  if (name.startsWith('copycat-') || name.startsWith('conversion-')) return lastMoveScenario(name, card);
  if (name.startsWith('contact-') || name.startsWith('ko-')) return knockoutScenario(name, card);
  if (name.startsWith('unburden-')) return unburdenScenario(name, card);
  if (name.startsWith('balloon-')) return balloonScenario(name, card);
  if (name === 'bounce-parting-shot') return reflectedPartingShotScenario(card);
  if (name.startsWith('bounce-')) return magicBounceScenario(name, card);
  if (name === 'entry-counters') return entryCountersScenario(card);
  return null;
};
