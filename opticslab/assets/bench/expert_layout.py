"""Save the expert layout (commanded positions/orientations, items, settings) for the H2 full-hint prompt."""
import json, sys, math
import expert_pilot as E
s = int(sys.argv[1])
env = E.build_expert_adaptive(s)
rows = []
for k, e in env.els.items():
    req = e.get("requested", {})
    rows.append(dict(id=k, item=e["item"], x=round(req.get("x", e["x"]), 1), y=round(req.get("y", e["y"]), 1),
                     normal_deg=round(e.get("requested_normal", math.degrees(e["normal"])), 3),
                     settings={a: b for a, b in e["params"].items() if a in ("tilt_deg", "order")}))
json.dump(dict(seed=s, port=env.port, optics=rows, geometry=env.expert_geometry), open(f"expert_layout_{s}.json", "w"),
          indent=1, default=float)
print(s, len(rows), flush=True)
