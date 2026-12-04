'use strict';
// Each request gets one final reply and can request a pre-search battle snapshot.
const readline = require('readline');
const engine = require('./engine');
const engineVersion = require('../../../node_modules/@pkmn/sim/package.json').version;

function writeBattle(req, {battle, opponentHPRanges}) {
  const frame = { id: req.id, event: 'battle_loaded' };
  let line;
  try {
    frame.battle = {
      engine_version: engineVersion,
      state: battle.toJSON(),
      opponent_hp_ranges: opponentHPRanges,
      // Showdown omits live request menus from its native serialized state.
      requests: battle.sides.map(side => side.activeRequest),
      resampled_orders: (req.state.pendingMoves || []).filter(order => !order.move)
        .map(({ side, slot }) => ({ side, slot })),
    };
    line = JSON.stringify(frame);
  } catch (err) {
    line = JSON.stringify({ id: req.id, event: 'battle_loaded', error: String(err).slice(0, 800) });
  }
  // Drain the snapshot before the synchronous search can exhaust the caller's deadline.
  return new Promise((resolve, reject) => {
    process.stdout.write(line + '\n', err => err ? reject(err) : resolve());
  });
}

async function reviewedSearch(req, lines) {
  let state = req.state;
  for (let attempt = 0; attempt < 2; attempt++) {
    const prepared = engine.prepareSearch(state, req.budget_ms, req.opts);
    await writeBattle({id: req.id, state}, prepared);
    const next = await lines.next();
    if (next.done) throw new Error('Review closed before approval');
    const command = JSON.parse(next.value);
    if (command.id !== req.id) throw new Error('Mismatched review request');
    if (command.cmd === 'run' && Number.isInteger(command.budget_ms) && command.budget_ms > 0) {
      return prepared.run(Math.min(req.budget_ms, command.budget_ms));
    }
    if (command.cmd !== 'rebuild' || attempt !== 0) throw new Error('Invalid review command');
    prepared.battle.destroy();
    state = command.state;
  }
}

async function handle(line, lines) {
  let req;
  try {
    req = JSON.parse(line);
  } catch (e) {
    return;
  }
  const out = { id: req.id };
  try {
    if (req.cmd === 'ping') out.ok = true;
    else if (req.cmd === 'search' && req.review_battle) out.result = await reviewedSearch(req, lines);
    else if (req.cmd === 'search') {
      const search = engine.prepareSearch(req.state, req.budget_ms || 3000, req.opts || {});
      if (req.capture_battle) await writeBattle(req, search);
      out.result = search.run();
    }
    else if (req.cmd === 'lineups') out.result = engine.evalLineups(req.req);
    else out.error = 'unknown cmd';
  } catch (e) {
    out.error = String((e && e.stack) || e).slice(0, 800);
  }
  process.stdout.write(JSON.stringify(out) + '\n');
}

(async () => {
  const rl = readline.createInterface({ input: process.stdin });
  const lines = rl[Symbol.asyncIterator]();
  for await (const line of lines) await handle(line, lines);
})();
