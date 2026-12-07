"""Find and cache the adaptive expert geometry of one instance (geometry_<seed>.json); merge with --merge."""
import json, os, sys
import expert_pilot as X
HERE = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1] == "--merge":
    out = {}
    import glob, re
    for f in sorted(glob.glob(os.path.join(HERE, "geometry_*.json"))):
        seed = int(re.search(r"geometry_(\d+)\.json", f).group(1))
        g = json.load(open(f)) if os.path.exists(f) else None
        if g and "error" not in g:
            out[seed] = g
    json.dump(out, open(os.path.join(HERE, "geometry.json"), "w"), indent=1); print("merged", sorted(out))
else:
    seed = int(sys.argv[1])
    try:
        g = X.build_expert_adaptive(seed).expert_geometry
    except RuntimeError as ex:
        g = {"error": str(ex)[:100]}
    json.dump(g, open(os.path.join(HERE, f"geometry_{seed}.json"), "w"), indent=1); print(seed, g)
