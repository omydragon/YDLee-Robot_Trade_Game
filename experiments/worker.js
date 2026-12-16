// Runs a batch of episodes and returns recorded decisions.
// usage: node worker.js <spec.json> <out.json>
// spec: {policies:{name:weights}, episodes:[ep...], greedy:bool, record:bool, bc:bool}
const fs = require('fs');
const m = require('./sim.js'); const P = m.MMPOL;
const spec = JSON.parse(fs.readFileSync(process.argv[2]));
const pols = Object.assign({}, P.MM_WEIGHTS, spec.policies || {});
const out = [];
for (const ep of spec.episodes) {
  const r = P.runEpisode(ep, pols, !!spec.greedy, !!spec.record);
  const res = { seed: ep.seed, n: ep.n, ctrl: ep.ctrl, win: r.win,
    total: { b: r.fin.b.total, r: r.fin.r.total } };
  if (spec.record && r.rec) res.rec = r.rec.map(d => ({ team: d.team, rid: d.rid, t: d.t,
    o: d.obs, s: d.st, a: d.a, lp: d.lp, m: d.mask, rew: d.rew, dt: d.dt, last: d.last || 0, term: d.term || 0 }));
  if (ep.bc && r.bc) res.bc = r.bc;
  out.push(res);
}
fs.writeFileSync(process.argv[3], JSON.stringify(out));
