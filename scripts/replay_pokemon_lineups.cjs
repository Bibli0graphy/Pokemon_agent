'use strict';
// Simulation worker for replay_pokemon_lineups.py. The selection request is seat-local.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {evalLineups, scoreLineupOpenings, simulateLineup} = require('../agent/pokemon/sim/engine');

const input = JSON.parse(fs.readFileSync(0, 'utf8'));

function select({req, rollouts}) {
  let ticks = 0;
  // evalLineups checks its clock immediately before each archived i,j,r sample.
  const result = evalLineups({...req, ms: rollouts}, () => ticks++);
  assert.equal(result.rollouts, rollouts, 'Replay lost an archived sample');
  assert.equal(result.coveredMatchups, req.ours.length * req.theirs.length);
  return result;
}

// A permutation in the high half of uint32 keeps all validation seeds disjoint
// from the small archival seeds. Competing teams receive identical seeds per matchup.
function validationSeed(seat, block, opening, trial) {
  const index = (((seat * 4 + block) * 32 + opening) * 256 + trial);
  return (0x80000000 | Math.imul(index + 1, 0x1e35a7bd)) >>> 0;
}

function validate({teams, opponents, actual, depth, seat, trials}) {
  const groups = [...opponents.map(o => o.mons), actual];
  assert(groups.length <= 32 && trials >= 1 && 2 * trials <= 256);
  const results = {};
  let rollouts = 0;
  const emptyCells = () => groups.map(() => ({sum: 0, count: 0}));
  const summary = cells => {
    const actualCell = cells.at(-1);
    const predicted = scoreLineupOpenings(cells.slice(0, opponents.length), opponents);
    return {...predicted, actual: actualCell.sum / actualCell.count};
  };
  for (const [id, team] of Object.entries(teams)) {
    const total = emptyCells(), blocks = [];
    for (let b = 0; b < 4; b++) {
      const cells = emptyCells();
      for (const [j, foe] of groups.entries()) {
        const count = j === opponents.length ? 2 * trials : trials;
        for (let k = 0; k < count; k++) {
          const value = simulateLineup(team, foe, validationSeed(seat, b, j, k), depth);
          assert(Number.isFinite(value), 'Invalid held-out simulation');
          cells[j].sum += value;
        }
        cells[j].count = count;
        total[j].sum += cells[j].sum;
        total[j].count += count;
        rollouts += count;
      }
      blocks.push(summary(cells));
    }
    results[id] = {...summary(total), blocks};
  }
  return {results, rollouts};
}

const result = input.stage === 'select' ? select(input) : validate(input);
process.stdout.write(JSON.stringify(result));
