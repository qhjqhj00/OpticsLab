"""Classify why an agent removed / re-placed optics (recap-2, 2026-11-19): interface friction vs experiment.

Events: every `remove`, every failed `place` (ok=false), and every `place` that re-uses an id removed earlier.
Categories:
  a design change   — deliberate change of the design (other grating, other separation, other architecture)
  b tool semantics  — misunderstanding of the interface: coordinates / angles convention, grating order sign or
                      output direction, align semantics, height levels, pickoff use, blind retries after an error,
                      probe optics placed only to find where a beam goes, collisions from guessed positions
  c beam path       — light does not reach the next optic / clipped / misaligned, for a physical reason that the
                      interface reported clearly
  d diagnostic      — clearing out test / measurement optics once the measurement was done
Classifier: deepseek-v4-pro on a compact transcript window (disclosed; spot-checked by hand, see plan/step7).
Usage: python friction.py runs/agent_lab_pro24_*.json  →  runs/friction_<tag>.json + summary
"""
import json, os, sys, collections

PROMPT = """You audit an AI agent working at a SIMULATED optical table through tools. Below is its compact
transcript (turn, tool, args -> result; TEXT = its own reasoning). For EACH event listed under EVENTS, decide why it
happened, using the context before and after it. Categories:
 a = deliberate design change (other grating / separation / architecture / position chosen on physics grounds)
 b = tool-semantics friction: misunderstood the interface (coordinate or angle convention, grating order sign or
     output direction, align/aim_to semantics, height levels, pickoff use), blind retries after an error, probe
     optics placed only to discover where a beam goes, collisions from guessed positions
 c = beam-path problem the interface reported clearly (light misses / is clipped at the next optic for a physical
     geometry reason the agent then fixed)
 d = removing test / diagnostic optics after their measurement was done
Return ONLY JSON: {"events": [{"turn": int, "id": str, "kind": "remove"|"failed_place"|"replace", "cat": "a"|"b"|"c"|"d",
"why": "<= 20 words"}], "friction_notes": "<= 80 words: which interface features caused most type-b events"}
"""


def compact(tr):
    lines = []
    for t in tr:
        if "tool" not in t:
            if t.get("text"):
                lines.append(f"{t['turn']} TEXT {t['text'][:400]}")
            continue
        if t["tool"] in ("compute", "refractive_index"):
            continue
        lines.append(f"{t['turn']} {t['tool']} {json.dumps(t.get('args'))[:220]} -> {str(t.get('result'))[:380]}")
    return "\n".join(lines)


def events(tr):
    removed, ev = set(), []
    for t in tr:
        if "tool" not in t:
            continue
        a, r = t.get("args") or {}, str(t.get("result"))
        if t["tool"] == "remove":
            removed.add(a.get("id")); ev.append((t["turn"], a.get("id"), "remove"))
        elif t["tool"] == "place":
            if '"ok": false' in r:
                ev.append((t["turn"], a.get("id"), "failed_place"))
            elif a.get("id") in removed:
                ev.append((t["turn"], a.get("id"), "replace"))
    return ev


def classify(tr):
    from openai import OpenAI
    cli = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=os.environ["DEEPSEEK_BASE_URL"])
    ev = events(tr)
    msg = PROMPT + "\nTRANSCRIPT:\n" + compact(tr) + "\n\nEVENTS:\n" + "\n".join(f"turn {a} id {b} {c}" for a, b, c in ev)
    r = cli.chat.completions.create(model="deepseek-v4-pro", temperature=0, response_format={"type": "json_object"},
                                    messages=[{"role": "user", "content": msg}])
    return ev, json.loads(r.choices[0].message.content)


def main():
    out, tot = {}, collections.Counter()
    for f in sys.argv[1:]:
        d = json.load(open(f))
        ev, res = classify(d["transcript"])
        c = collections.Counter(e.get("cat") for e in res.get("events", []))
        tot.update(c)
        out[os.path.basename(f)] = dict(n_events=len(ev), counts=dict(c), **res)
        print(os.path.basename(f), len(ev), dict(c), "|", res.get("friction_notes", "")[:300], flush=True)
    n = sum(tot.values()) or 1
    summ = {k: dict(n=v, share=round(v / n, 3)) for k, v in sorted(tot.items())}
    tag = os.path.basename(sys.argv[1]).rsplit("_", 1)[0]
    json.dump(dict(runs=out, total=summ), open(f"runs/friction_{tag}.json", "w"), indent=1)
    print("TOTAL", summ)


if __name__ == "__main__":
    main()
