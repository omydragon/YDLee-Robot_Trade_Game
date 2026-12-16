"""Build the headless Node.js module sim.js from the browser simulator (core between //SIM-START and //SIM-END
plus the strategy layer), exposing runEpisode for training and evaluation."""
import sys
src = sys.argv[1] if len(sys.argv) > 1 else '../simulator/robot_trade_3d_en.html'
L = open(src, encoding='utf8').read().split('\n')
a = next(i for i, l in enumerate(L) if l.strip() == '//SIM-START')
b = next(i for i, l in enumerate(L) if l.strip() == '//SIM-END')
e = next(i for i, l in enumerate(L) if 'return {setup(ctrl)' in l)
e2 = next(i for i in range(e, len(L)) if '})();' in L[i])
strat = '\n'.join(L[b + 1:e2 + 1]).replace('return {setup(ctrl)', 'return {runEpisode,MM_WEIGHTS,obs,gstate,ACTS_:ACTS,margin,setup(ctrl)', 1)
js = 'const performance={now:()=>Date.now()};\n' + '\n'.join(L[a:b + 1]) + '\n' + strat + '\nmodule.exports={MMPOL,S:()=>S,HOUSES,setHouse};\n'
open('sim.js', 'w', encoding='utf8').write(js)
print('sim.js written')
