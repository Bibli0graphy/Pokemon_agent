'use strict';
// Run with node scripts/replay_pokemon_switch_replies.cjs [number of paired matches].
// The simulator input is the archived request from the predicting seat. The other
// seat's simultaneous order is used only to score the completed shortlist.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {toID} = require('@pkmn/sim');
const {prepareSearch} = require('../agent/pokemon/sim/engine');

const count = Number(process.argv[2] ?? 10);
assert(Number.isSafeInteger(count) && count > 0, 'Expected a positive match count');
const directory = path.join(__dirname, '../logs/pokemon');
const games = [];
for (const entry of fs.readdirSync(directory, {withFileTypes: true})) {
  if (!entry.isDirectory()) continue;
  const files = [1, 2].map(n => path.join(directory, entry.name, `player-${n}.jsonl`));
  if (!files.every(f => fs.existsSync(f))) continue;
  const first = files.map(f => JSON.parse(fs.readFileSync(f, 'utf8').split('\n', 1)[0]).timestamp_utc);
  games.push({name: entry.name, files, start: first.sort()[0]});
}
assert(games.length >= count, 'Insufficient paired logs');
games.sort((a, b) => a.start.localeCompare(b.start) || a.name.localeCompare(b.name));
const latest = games.slice(-count);

function turnRecords(file) {
  const turns = new Map();
  for (const line of fs.readFileSync(file, 'utf8').trimEnd().split('\n')) {
    const row = JSON.parse(line);
    if (row.event !== 'decision' || row.phase !== 'moving' || row.observation.force_switch.some(Boolean)) continue;
    assert(!turns.has(row.turn), `Ambiguous turn ${row.turn} in ${file}`);
    turns.set(row.turn, row);
  }
  return turns;
}

function matches(option, action) {
  if (option.type !== action.type) return false;
  if (option.type === 'switch') return toID(option.species) === toID(action.species);
  if (option.type === 'move') return option.move_id === toID(action.move_id) && option.target === (action.target || 0);
  return option.type === 'pass';
}

const quotas = [0, 2, 4, 6];
const stats = quotas.map(quota => ({quota, switches: 0, knownSwitches: 0, switchHits: 0, switchSlotHits: 0,
  stays: 0, stayHits: 0, totalHits: 0}));
for (const {name, files} of latest) {
  const seats = files.map(turnRecords);
  for (const [seat, turns] of seats.entries()) {
    for (const [turn, row] of turns) {
      const context = `${name} player ${seat + 1} turn ${turn}`;
      const peer = seats[1 - seat].get(turn);
      assert(peer, `Missing other seat: ${context}`);
      const search = row.simulator_calls?.findLast(c => c.input.cmd === 'search' && c.status === 'completed');
      assert(search, `Missing archived search: ${context}`);
      const rebuild = search.review_commands?.findLast(c => c.cmd === 'rebuild');
      const state = rebuild?.state ?? search.input.state;
      const ordinarySwitches = new Map();
      for (const tally of stats) {
        const options = {...search.input.opts, foeSwitchSlots: tally.quota};
        const prepared = prepareSearch(state, -1, options);
        try {
          const result = prepared.run(-1);
          assert.equal(result.failed, 0, result.firstError || context);
          for (const {team, replies} of result.opponentScenarios) {
            const key = team.join('/');
            assert(replies.length <= (options.maxTheirs || 16), context);
            assert.equal(new Set(replies.map(r => JSON.stringify(r.slots))).size, replies.length, context);
            const weight = replies.reduce((sum, r) => sum + r.w, 0);
            assert(replies.every(r => r.w > 0) && Math.abs(weight - 1) < 1e-8, context);
            const singles = replies.filter(r => r.slots.some(o => o.type === 'switch') && r.slots.some(o => o.type === 'move')).length;
            if (tally.quota === 0) ordinarySwitches.set(key, singles);
            else assert(singles <= Math.max(tally.quota, ordinarySwitches.get(key)), context);
          }
          const actions = [peer.action.slot_0, peer.action.slot_1];
          const replies = result.opponentScenarios.flatMap(s => s.replies);
          const hit = replies.some(r => actions.every((a, slot) => matches(r.slots[slot], a)));
          tally.totalHits += Number(hit);
          const switched = [0, 1].filter(slot => actions[slot].type === 'switch');
          if (switched.length) {
            tally.switches++;
            tally.switchHits += Number(hit);
            const known = result.opponentScenarios.some(s => switched.every(i => s.team.includes(toID(actions[i].species))));
            tally.knownSwitches += Number(known);
            if (known && replies.some(r => switched.every(i => matches(r.slots[i], actions[i])))) {
              tally.switchSlotHits++;
            }
          } else {
            tally.stays++;
            tally.stayHits += Number(hit);
          }
        } finally {
          prepared.battle.destroy();
        }
      }
    }
  }
}
console.log(latest.map(g => g.name.slice(0, 8)).join(' '));
console.table(stats);
