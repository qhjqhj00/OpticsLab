"""Per-arm energy fraction into the crystal for the expert layout (energy rule reference). <seed> → expert_energy_<seed>.json"""
import json, sys, time
import expert_pilot as E, score as SC
s = int(sys.argv[1]); t = time.time()
env = E.build_expert_adaptive(s)
e = SC.arm_energies(env, "X")
json.dump(dict(seed=s, arm_energy=e, hours=env.hours0 - env.hours, sec=round(time.time() - t)), open(f"expert_energy_{s}.json", "w"))
print(s, e, flush=True)
