'use strict';

// Evaluate an offered move on this decision's board. Never execute a move or read either side's choice.
const OPENERS = new Set(['fakeout', 'firstimpression']);
const PRIORITY_BLOCKERS = ['armortail', 'dazzling', 'queenlymajesty'];
const BYPASS_ABILITIES = ['moldbreaker', 'turboblaze', 'teravolt'];
const SURGES = {grassysurge: 'grassyterrain', mistysurge: 'mistyterrain', psychicsurge: 'psychicterrain',
  electricsurge: 'electricterrain', hadronengine: 'electricterrain'};
const ABSORBED_TYPE = {flashfire: 'Fire', wellbakedbody: 'Fire', waterabsorb: 'Water', dryskin: 'Water',
  stormdrain: 'Water', lightningrod: 'Electric', motordrive: 'Electric', voltabsorb: 'Electric',
  sapsipper: 'Grass', eartheater: 'Ground'};
const REDIRECTION = new Set(['followme', 'ragepowder', 'allyswitch', 'spotlight']);
const CHANGE_IMMUNITY = new Set(['soak', 'magicpowder', 'trickortreat', 'forestscurse', 'roost', 'gravity',
  'smackdown', 'thousandarrows', 'gastroacid', 'skillswap', 'worryseed', 'entrainment', 'trick', 'switcheroo']);
const SCREENS = new Set(['reflect', 'lightscreen', 'auroraveil']);
const SCREEN_REMOVERS = new Set(['brickbreak', 'psychicfangs', 'ragingbull', 'defog', 'courtchange']);
const TEAM_CURES = new Set(['healbell', 'aromatherapy', 'junglehealing', 'lunarblessing']);
const CURE_BERRY = {slp: 'chestoberry', par: 'cheriberry', brn: 'rawstberry', psn: 'pechaberry',
  tox: 'pechaberry', frz: 'aspearberry'};

function policyMove(b, user, base) {
  const ability = user.getAbility();
  const modifyType = base.onModifyType || ability.onModifyType || user.volatiles.electrify || b.field.pseudoWeather.iondeluge;
  const modifyPriority = base.onModifyPriority || ability.onModifyPriority;
  const terrainSpread = base.id === 'expandingforce' && b.field.isTerrain('psychicterrain') && user.isGrounded();
  if (!modifyType && !modifyPriority && !terrainSpread) return base;
  const move = b.dex.getActiveMove(base.id);
  // Showdown determines queue priority before resolving the move's type. Only mutate the private move copy.
  if (modifyPriority) {
    const priority = b.singleEvent('ModifyPriority', move, null, user, null, null, base.priority);
    move.priority = b.runEvent('ModifyPriority', user, null, move, priority);
  }
  if (modifyType) {
    b.singleEvent('ModifyType', move, null, user, null, move, move);
    b.runEvent('ModifyType', user, null, move, move);
  }
  if (terrainSpread) b.singleEvent('ModifyMove', move, null, user, null, move, move);
  return move;
}

function hasItem(p, id) {
  if (p.isActive) return p.hasItem(id);
  // Bench items are suppressed by Showdown until entry. This lookup is for a prospective switch.
  return p.item === id && !p.battle.field.pseudoWeather.magicroom && p.ability !== 'klutz';
}

function hasAbility(p, ids, change) {
  if (!change) return p.hasAbility(ids);
  if (Array.isArray(ids) ? !ids.includes(p.ability) : ids !== p.ability) return false;
  return p.getAbility().flags.cantsuppress || (!p.volatiles.gastroacid &&
    (!change.gas || p.ability === 'neutralizinggas' || hasItem(p, 'abilityshield')));
}

function ignoresAbility(user, move, target, change) {
  return (move.ignoreAbility || hasAbility(user, BYPASS_ABILITIES, change)) && !hasItem(target, 'abilityshield');
}

function canFlinch(user, move, target) {
  return !user.hasAbility('sheerforce') && !target.hasItem('covertcloak') &&
    (!target.hasAbility(['innerfocus', 'shielddust']) || ignoresAbility(user, move, target)) &&
    (!target.volatiles.substitute || user.hasAbility('infiltrator')) && !target.volatiles.dynamax;
}

function grounded(b, user, move, target, change, ignoreFlying = false) {
  if (!change) {
    const native = target.isGrounded(ignoreFlying);
    if (native !== null || !ignoresAbility(user, move, target)) return Boolean(native);
    // Showdown reports Levitate first. Ignoring it still leaves other sources of airborne status.
    return !target.volatiles.magnetrise && !target.volatiles.telekinesis && !target.hasItem('airballoon');
  }
  if (b.field.pseudoWeather.gravity || target.volatiles.ingrain || target.volatiles.smackdown || hasItem(target, 'ironball')) return true;
  if ((!ignoreFlying && target.hasType('Flying')) || target.volatiles.magnetrise || target.volatiles.telekinesis ||
      hasItem(target, 'airballoon')) return false;
  return !hasAbility(target, 'levitate', change) || ignoresAbility(user, move, target, change);
}

function hitBlock(b, user, move, target, change) {
  const terrain = change ? change.terrain : b.field.terrain;
  const ally = target.isAlly(user);
  if (!ally && move.priority > 0.1) {
    if (terrain === 'psychicterrain' && grounded(b, user, move, target, change) && !target.isSemiInvulnerable()) return 'terrain';
    if (target.side.active.some(active => {
      const p = change && active === change.from ? change.into : active;
      return p && !p.fainted && hasAbility(p, PRIORITY_BLOCKERS, change) && !ignoresAbility(user, move, p, change);
    })) {
      return 'priorityAbility';
    }
  }
  if (!ally && move.pranksterBoosted && !b.dex.getImmunity('prankster', target)) return 'prankster';
  if (move.flags.powder && (target.hasType('Grass') || hasItem(target, 'safetygoggles') ||
      (hasAbility(target, 'overcoat', change) && !ignoresAbility(user, move, target, change)))) return 'powder';
  const ability = target.ability;
  if ((ABSORBED_TYPE[ability] === move.type || (ability === 'soundproof' && move.flags.sound) ||
      (ability === 'telepathy' && ally && target !== user && move.category !== 'Status') ||
      (ability === 'bulletproof' && move.flags.bullet) || (ability === 'windrider' && move.flags.wind) ||
      (ability === 'goodasgold' && move.category === 'Status')) &&
      hasAbility(target, ability, change) && !ignoresAbility(user, move, target, change)) return 'ability';
  if (move.category === 'Status' && move.status) {
    if ((terrain === 'mistyterrain' || (terrain === 'electricterrain' && move.status === 'slp')) &&
        grounded(b, user, move, target, change)) return 'terrain';
    if (!b.dex.getImmunity(move.status, target) &&
        !(['psn', 'tox'].includes(move.status) && hasAbility(user, 'corrosion', change))) return 'status';
    if (move.status === 'slp' && target.status) return 'occupiedStatus';
  }
  // Most status moves ignore ordinary type matchups. Thunder Wave explicitly opts in to them.
  if (move.category === 'Status' && move.ignoreImmunity === undefined) return null;
  if (move.id === 'struggle' || move.flags.futuremove || move.ignoreImmunity === true) return null;
  if ((move.type === 'Normal' || move.type === 'Fighting') && hasAbility(user, ['scrappy', 'mindseye'], change)) return null;
  if (change && move.type === 'Ground') {
    return move.ignoreImmunity?.Ground || grounded(b, user, move, target, change, hasItem(target, 'ringtarget')) ? null : 'immunity';
  }
  // Only Ground and natural type immunities need the simulator's grounding / NegateImmunity checks.
  if (move.type !== 'Ground' && b.dex.getImmunity(move.type, target)) return null;
  if (target.runImmunity(move) || (change && hasItem(target, 'ringtarget'))) return null;
  if (move.type === 'Ground' && grounded(b, user, move, target, change, hasItem(target, 'ringtarget'))) return null;
  return 'immunity';
}

function canSwitch(p) {
  return p && !p.fainted && !p.trapped;
}

function switchContext(b, from, into) {
  const gas = into.ability === 'neutralizinggas' || b.getAllActive().some(p => p !== from && p.hasAbility('neutralizinggas'));
  const change = {slot: from.position, from, into, gas, terrain: b.field.terrain};
  if (SURGES[into.ability] && hasAbility(into, into.ability, change)) change.terrain = SURGES[into.ability];
  return change;
}

function canEatBerry(p, change) {
  return !p.side.foe.active.some(active => {
    const foe = active === change?.from ? change.into : active;
    return foe && !foe.fainted && hasAbility(foe, ['unnerve', 'asoneglastrier', 'asonespectrier'], change);
  });
}

function fractionalPriority(p, move, allowRandomBoost) {
  if (p.hasItem('custapberry') && canEatBerry(p) &&
      p.hp <= p.maxhp / (p.hasAbility('gluttony') && p.abilityState.gluttony ? 2 : 4)) return 0.1;
  const slowStatus = move.category === 'Status' && p.hasAbility('myceliummight');
  if (allowRandomBoost && !slowStatus && (p.hasItem('quickclaw') ||
      (move.category !== 'Status' && p.hasAbility('quickdraw')))) return 0.1;
  return slowStatus || p.hasItem(['laggingtail', 'fullincense']) || p.hasAbility('stall') ? -0.1 : 0;
}

function canPrecede(p, earlier, user, move) {
  if (earlier.priority !== move.priority) return earlier.priority > move.priority;
  const first = fractionalPriority(p, earlier, true), second = fractionalPriority(user, move, false);
  if (first !== second) return first > second;
  return p.speed >= user.speed; // Native action speeds already account for Trick Room; ties can go either way.
}

function offeredMoves(p) {
  return p.side.activeRequest?.active?.[p.position]?.moves || p.moveSlots;
}

function canWake(p, change) {
  const {time, startTime, sleepFloor} = p.statusState;
  const floor = sleepFloor ?? (p.statusState.source === p && p.lastMove?.id === 'rest' ? 3 : 2);
  // Use the earliest publicly possible wake-up, even if this rollout drew a longer sleep.
  const remaining = Math.max(1, floor - (startTime - time));
  return remaining <= (hasAbility(p, 'earlybird', change) ? 2 : 1);
}

function statusCanClear(b, user, move, target, change) {
  const entering = target === change?.into;
  if (entering) {
    const conditions = target.side.slotConditions[change.slot];
    if (conditions.healingwish || conditions.lunardance) return true;
  }
  if ((hasItem(target, 'lumberry') || hasItem(target, CURE_BERRY[target.status])) && canEatBerry(target, change)) return true;
  for (const p of b.getAllActive()) {
    if (p === user || p === change?.from) continue;
    const wake = p === target && (p.status === 'frz' || (p.status === 'slp' && canWake(p, change)));
    for (const slot of offeredMoves(p)) {
      if (slot.disabled || slot.pp === 0) continue;
      const m = b.dex.moves.get(slot.id);
      const cure = (p.side === target.side && TEAM_CURES.has(m.id)) || (p !== target && m.id === 'purify') ||
        (target.status === 'frz' && p !== target && (m.type === 'Fire' && m.category !== 'Status' || m.thawsTarget));
      if (!wake && !cure) continue;
      if (!wake && (p.volatiles.flinch || (p.status === 'slp' && !canWake(p, change)))) continue;
      if (canPrecede(p, policyMove(b, p, m), user, move)) return true;
    }
  }
  return false;
}

function canReceive(b, user, move, target, change) {
  const reason = hitBlock(b, user, move, target, change);
  return !reason || (reason === 'occupiedStatus' && statusCanClear(b, user, move, target, change));
}

function screenCanBeRemoved(b, user, move) {
  for (const side of b.sides) {
    const cleaners = b.possibleSwitches(side).filter(p => p.ability === 'screencleaner');
    for (const p of side.active) {
      if (!p || p === user || p.fainted) continue;
      if (canSwitch(p) && cleaners.some(into => hasAbility(into, 'screencleaner', switchContext(b, p, into)))) return true;
      if (p.volatiles.flinch || (p.status === 'slp' && !canWake(p))) continue;
      for (const slot of offeredMoves(p)) {
        if (slot.disabled || slot.pp === 0 || !SCREEN_REMOVERS.has(slot.id)) continue;
        const removal = policyMove(b, p, b.dex.moves.get(slot.id));
        if (!canPrecede(p, removal, user, move)) continue;
        if (removal.id === 'courtchange') {
          if (!user.side.foe.sideConditions[move.sideCondition]) return true;
        } else if (user.side.active.some(t => t && t !== p && !t.fainted && !hitBlock(b, p, removal, t))) {
          return true;
        }
      }
    }
  }
  return false;
}

function switchAlternative(b, user, move, target) {
  for (const side of b.sides) {
    const bench = b.possibleSwitches(side);
    for (const from of side.active) {
      if (from === user || !canSwitch(from)) continue;
      for (const into of bench) {
        if (from !== target && !SURGES[into.ability] && !PRIORITY_BLOCKERS.includes(from.ability) &&
            ![from.ability, into.ability].includes('neutralizinggas')) continue;
        const change = switchContext(b, from, into);
        const occupant = from === target ? into : target;
        if (canReceive(b, user, move, occupant, change)) return {target: occupant, change};
      }
    }
  }
  return null;
}

// If the current occupant is protected, keep lines that can work on a switch, redirection or field change.
function alternativeTarget(b, user, move, target, reason) {
  if (reason === 'occupiedStatus' && statusCanClear(b, user, move, target)) return {target};
  const switchLine = switchAlternative(b, user, move, target);
  if (switchLine) return switchLine;
  const partner = target.side.active.find(p => p && p !== target && !p.fainted);
  const retarget = partner && canReceive(b, user, move, partner);
  for (const p of b.getAllActive()) {
    if (p === user) continue;
    for (const s of p.moveSlots) {
      if (!s.pp || s.disabled || (OPENERS.has(s.id) && p.activeMoveActions)) continue;
      const m = b.dex.moves.get(s.id);
      const changesBlock = reason === 'terrain' ? (m.terrain && m.terrain !== b.field.terrain) ||
        ['defog', 'icespinner', 'steelroller', 'magnetrise', 'telekinesis'].includes(m.id) :
        reason !== 'occupiedStatus' && CHANGE_IMMUNITY.has(m.id);
      const redirects = retarget && REDIRECTION.has(m.id) && (p === partner || m.id === 'spotlight' ||
        (p === target && m.id === 'allyswitch'));
      // If another attack can remove the selected occupant first, Showdown may retarget to its partner.
      const removesTarget = retarget && (p === target ? m.selfdestruct : p.side === user.side && m.category !== 'Status');
      if (!changesBlock && !redirects && !removesTarget) continue;
      const earlier = policyMove(b, p, m);
      if (earlier.priority < move.priority) continue;
      if (changesBlock) return {target};
      if (redirects || p === target || !hitBlock(b, p, earlier, target)) return {target: partner};
    }
  }
  // A move whose effective type depends on the field or form may change before it executes.
  if (reason === 'immunity' && move.onModifyType) return {target};
  return null;
}

function assessOption(b, user, move, option) {
  option.move = move;
  if (OPENERS.has(move.id) && user.activeMoveActions > 0) {
    option.fails = true;
    return option;
  }
  if (SCREENS.has(move.sideCondition) && user.side.sideConditions[move.sideCondition]) {
    option.fails = !screenCanBeRemoved(b, user, move);
    return option;
  }
  if (move.id === 'followme' || move.id === 'ragepowder') {
    // Even a lone redirector can draw an opponent's ally-targeted move when two opponents remain.
    option.fails = !user.side.active.some(p => p && p !== user && !p.fainted) &&
      user.side.foe.active.filter(p => p && !p.fainted).length < 2;
    return option;
  }
  // These moves can still change the user's side or create a delayed attack when the current target is immune.
  if (move.selfdestruct || move.flags.futuremove) return option;
  const spread = move.target === 'allAdjacentFoes' || move.target === 'allAdjacent';
  if (option.target <= 0 && !spread) return option;  // Self, ally and field moves do not face opposing terrain protection.
  const targets = spread ? user.side.foe.active : [user.getAtLoc(option.target)];
  const live = targets.filter(p => p && !p.fainted && p.hp > 0);
  const blocked = [];
  for (const target of live) {
    const reason = hitBlock(b, user, move, target);
    if (reason) blocked.push({target, reason});
  }
  if (blocked.length) option.blocked = blocked.map(entry => entry.target);
  if (blocked.length && blocked.length === live.length) {
    for (const {target, reason} of blocked) {
      const alternative = alternativeTarget(b, user, move, target, reason);
      if (alternative) {
        option.conditional = alternative;
        return option;
      }
    }
    option.fails = true;
  }
  return option;
}

module.exports = {policyMove, assessOption, canFlinch, hitBlock};
