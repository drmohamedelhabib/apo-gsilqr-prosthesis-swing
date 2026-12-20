"""Stage 3d: LaTeX tables, macros and a full CSV summary of the test results.

Usage: python3 -I scripts/s3_tables.py   (from the repository root, after s3_stats.py)
Writes results/stage3/tables/stage3_*.tex (or to the folder in the environment variable
TABLE_DIR) and results/stage3/test_summary.csv.
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "stage3"
REP = Path(os.environ.get("TABLE_DIR", ROOT / "results" / "stage3" / "tables"))
REP.mkdir(parents=True, exist_ok=True)
st = json.load(open(RES / "test_stats.json"))
met = json.load(open(RES / "test_metrics.json"))
sub = json.load(open(RES / "test_subgroups.json"))
ORDER = ["PID", "CTC-PID", "I-LQR", "GS-I-LQR"]
BASE = ["PID", "CTC-PID", "I-LQR"]
ABL = ["GS-I-LQR (no hold)", "GS-I-LQR (no scheduling)", "GS-I-LQR (no knee flexion)"]
GROUPS = [("nominal", "Nominal"), ("pace", "Walking pace"), ("terrain", "Uneven ground, all trials"),
          ("terrain_contact", "Uneven ground, contact subgroup"), ("device", "Device variation"), ("impact", "Impact")]
SHORTLAB = {"nominal": "Nominal", "pace": "Walking pace", "terrain": "Uneven ground", "terrain_contact": "\\quad contact subgroup",
            "device": "Device variation", "impact": "Impact"}
OUT = {"rmse": ("Tracking RMSE, mean of hip and knee", "deg"), "rmse_h": ("Hip RMSE", "deg"), "rmse_k": ("Knee RMSE", "deg"),
       "itae": ("ITAE, hip + knee", "rad s$^2$"), "min_clear": ("Minimum foot clearance", "cm"),
       "impulse": ("Contact impulse", r"N$\cdot$s"), "max_fn": ("Peak contact force", "N"),
       "knee_stop": ("Knee-stop torque", r"N$\cdot$m"), "peak_h": ("Peak hip torque", r"N$\cdot$m"),
       "peak_k": ("Peak knee torque", r"N$\cdot$m"), "effort": ("Actuator effort", r"N$^2$m$^2$s"),
       "sat": (r"Time at a torque limit", r"\% of swing"), "heel_err": ("Heel placement error", "cm")}


def f(x, d=3):
    """Unsigned value with about three significant digits (LaTeX)."""
    if not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1000:
        t = f"{x:,.0f}".replace(",", "{,}")
    elif a >= 100:
        t = f"{x:.0f}"
    elif a >= 10:
        t = f"{x:.1f}"
    elif a >= 1:
        t = f"{x:.2f}"
    elif a >= 1e-4:
        t = f"{x:.{max(d, int(np.ceil(-np.log10(a))) + 2)}f}"
    else:
        m, e = f"{x:.2e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$".replace("$-", "$-")
    return t.replace("-", "$-$")


def sg(x, d=3):
    """Signed value (explicit + for positive numbers)."""
    t = f(x, d)
    return ("+" + t) if (np.isfinite(x) and x > 0) else t


def f4(x):
    """Primary-outcome medians: four decimals below 1 deg."""
    return f"{x:.4f}" if abs(x) < 1 else f(x)


def pv(p):
    if p < 0.001:
        return r"$<$0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def mi(t):
    return t


# ---------------------------------------------------------------- macros
macros = {}
n_sub = len(np.flatnonzero(sub["terrain"]["in_path"]))
macros["NSub"] = str(n_sub)
macros["PctSub"] = f"{100 * n_sub / 250:.1f}"
dep = np.array(sub["terrain"]["depth_cm"])[np.array(sub["terrain"]["in_path"])]
macros["SubDepthMed"], macros["SubDepthMax"] = f"{np.median(dep):.2f}", f"{dep.max():.2f}"
for g, _ in GROUPS:
    r = st[g]["rmse"]
    tag = g.replace("_", "").capitalize()
    for k, kt in zip(ORDER, ("Pid", "Ctc", "Ilqr", "Gs")):
        macros[f"Rmse{tag}{kt}"] = (f if g == "terrain_contact" else f4)(r["median"][k][0])
    for b, bt in zip(BASE, ("Pid", "Ctc", "Ilqr")):
        macros[f"Hl{tag}{bt}"] = sg(r["vs"][b]["hl"][0])
        macros[f"P{tag}{bt}"] = pv(r["vs"][b]["p_holm"])
c = st["terrain_contact"]
for o in ("impulse", "effort", "sat", "max_fn", "rmse_h", "rmse_k", "knee_stop", "heel_err"):
    for k, kt in zip(ORDER, ("Pid", "Ctc", "Ilqr", "Gs")):
        macros[f"C{o.replace('_', '').capitalize()}{kt}"] = f(c[o]["median"][k][0])
    for b, bt in zip(BASE, ("Pid", "Ctc", "Ilqr")):
        macros[f"CHl{o.replace('_', '').capitalize()}{bt}"] = mi(sg(c[o]["vs"][b]["hl"][0], 3))
        macros[f"CP{o.replace('_', '').capitalize()}{bt}"] = pv(c[o]["vs"][b]["p_holm"])
        if o == "impulse":      # size of the reduction, for the running text
            macros[f"CHlImpulse{bt}Abs"] = f"{abs(c[o]['vs'][b]['hl'][0]):.3f}"
for o in ("scuff", "trip"):
    e = st["terrain"][o]
    for k, kt in zip(ORDER, ("Pid", "Ctc", "Ilqr", "Gs")):
        macros[f"N{o.capitalize()}{kt}"] = str(e["count"][k])
    macros[f"Q{o.capitalize()}P"] = pv(e["cochran_p"])
for a, at in zip(ABL, ("Hold", "Sched", "Lift")):
    for g, gt in (("terrain_contact", "C"), ("terrain", "A")):
        for o in ("rmse", "impulse"):
            e = st["ablation"][g][o]["vs"][a]
            macros[f"Ab{gt}{o.capitalize()}{at}"] = mi(sg(e["hl"][0], 3))
            macros[f"Ab{gt}{o.capitalize()}{at}P"] = pv(e["p_holm"])
# knee-stop contacts (descriptive)
idx = np.flatnonzero(sub["terrain"]["in_path"])
for k, kt in zip(ORDER + ABL, ("Pid", "Ctc", "Ilqr", "Gs", "GsNoHold", "GsNoSched", "GsNoLift")):
    ks = np.array(met["terrain"][k]["knee_stop"])
    macros[f"Ks{kt}"] = str(int((ks[idx] > 0).sum()))
    sat = np.array(met["terrain"][k]["sat_time"])
    macros[f"Sat{kt}"] = str(int((sat[idx] > 0).sum()))
fails = sum(int(np.sum(met[g][k]["failed"])) for g in met for k in met[g])
macros["NFail"] = str(fails)
with open(REP / "stage3_numbers.tex", "w") as fh:
    for k, v in macros.items():
        fh.write(rf"\newcommand{{\s{k}}}{{{v}}}" + "\n")

# ---------------------------------------------------------------- Table: primary outcome medians
rows = []
for g, lab in GROUPS:
    r = st[g]["rmse"]
    fm = f if g == "terrain_contact" else f4
    cells = [f"{fm(r['median'][k][0])} {{\\scriptsize[{fm(r['median'][k][1])}, {fm(r['median'][k][2])}]}}" for k in ORDER]
    rows.append(f"{SHORTLAB[g]} & {st[g]['n']} & " + " & ".join(cells) + r" \\")
(REP / "stage3_primary_rows.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table: paired comparisons, primary outcome
rows = []
for g, lab in GROUPS:
    r = st[g]["rmse"]["vs"]
    for j, b in enumerate(BASE):
        hl, lo, hi = r[b]["hl"]
        rb = f"{r[b]['rb']:+.2f}".replace("-", "$-$")
        rows.append(f"{lab if j == 0 else ''} & {b} & {sg(hl)} & [{sg(lo)}, {sg(hi)}] & {pv(r[b]['p_holm'])} & {rb}" + r" \\")
    rows.append(r"\addlinespace[3pt]")
(REP / "stage3_compare_rows.tex").write_text("\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- Table: contact subgroup, secondary outcomes
rows = []
for o in ("impulse", "max_fn", "rmse_h", "rmse_k", "itae", "effort", "sat", "peak_h", "peak_k", "knee_stop", "heel_err", "min_clear"):
    e = c[o]
    name, unit = OUT[o]
    hl, lo, hi = e["vs"]["I-LQR"]["hl"]
    rows.append(f"{name} ({unit}) & " + " & ".join(f(e["median"][k][0]) for k in ORDER) +
                f" & {mi(sg(hl))} {{\\scriptsize[{mi(sg(lo))}, {mi(sg(hi))}]}} & {pv(e['vs']['I-LQR']['p_holm'])}" +
                f" & {mi(sg(e['vs']['CTC-PID']['hl'][0]))} & {pv(e['vs']['CTC-PID']['p_holm'])}" + r" \\")
(REP / "stage3_contact_rows.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table: other secondary outcomes, scenarios without contact
rows = []
for g, lab in (("nominal", "Nominal"), ("pace", "Walking pace"), ("device", "Device variation"), ("impact", "Impact")):
    first = True
    for o in ("effort", "peak_h", "peak_k", "heel_err"):
        e = st[g][o]
        name, unit = OUT[o]
        cells = " & ".join(f(e["median"][k][0]) for k in ORDER)
        cmp_ = " & ".join(f"{sg(e['vs'][b]['hl'][0])}, {pv(e['vs'][b]['p_holm'])}" for b in ("I-LQR", "CTC-PID"))
        rows.append(f"{lab if first else ''} & {name} ({unit}) & {cells} & {cmp_}" + r" \\")
        first = False
    rows.append(r"\addlinespace[2pt]")
(REP / "stage3_secondary_rows.tex").write_text("\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- Table: binary outcomes (uneven ground)
rows = []
for o, lab in (("scuff", "Scuff (any foot contact)"), ("trip", "Trip (foot arrested during contact)")):
    e = st["terrain"][o]
    cells = " & ".join(str(e["count"][k]) for k in ORDER)
    mc = " & ".join(f"{e['vs'][b]['gs_only']}/{e['vs'][b]['base_only']}, {pv(e['vs'][b]['p_holm'])}" for b in BASE)
    rows.append(f"{lab} & {cells} & {pv(e['cochran_p'])} & {mc}" + r" \\")
(REP / "stage3_binary_rows.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table: ablation
rows = []
for a, lab in zip(ABL, ("Without integrator hold", "Without scheduling", "Without knee flexion")):
    for j, (g, glab) in enumerate((("terrain_contact", f"contact ({n_sub})"), ("terrain", "all (250)"))):
        cells = []
        for o in ("rmse", "impulse"):
            e = st["ablation"][g][o]["vs"][a]
            hl, lo, hi = e["hl"]
            cells.append(f"{sg(hl)} & [{sg(lo)}, {sg(hi)}] & {pv(e['p_holm'])}")
        rows.append(f"{lab if j == 0 else ''} & {glab} & " + " & ".join(cells) + r" \\")
    rows.append(r"\addlinespace[3pt]")
(REP / "stage3_ablation_rows.tex").write_text("\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- full CSV (supplementary)
with open(RES / "test_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["group", "outcome", "unit", "controller", "n", "median", "ci_low", "ci_high", "friedman_p",
                "comparison", "hl_difference", "hl_ci_low", "hl_ci_high", "p_wilcoxon", "p_holm", "rank_biserial"])
    for g, _ in GROUPS:
        for o, (name, unit) in OUT.items():
            e = st[g][o]
            for k in ORDER:
                m = e["median"][k]
                if k == "GS-I-LQR":
                    for b in BASE:
                        v = e["vs"][b]
                        w.writerow([g, o, unit.replace("$", "").replace("\\cdot", "*").replace("\\%", "%"), k, st[g]["n"],
                                    m[0], m[1], m[2], e["friedman_p"], f"GS-I-LQR minus {b}", *v["hl"], v["p"], v["p_holm"], v["rb"]])
                else:
                    w.writerow([g, o, unit.replace("$", "").replace("\\cdot", "*").replace("\\%", "%"), k, st[g]["n"],
                                m[0], m[1], m[2], e["friedman_p"], "", "", "", "", "", "", ""])
print("written", len(macros), "macros")
