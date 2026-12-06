import os
from pymol import cmd
import numpy as np
from collections import deque

D = os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project"))
SUG = "NAG+NDG+BMA+MAN+GAL+FUC+BGC+SIA+FUL+NGA"

def tree(obj, chain="A", resi="146"):
    nd = cmd.get_coords(f"{obj} and chain {chain} and resi {resi} and name ND2")
    if nd is None or len(nd) == 0:
        return {}, []
    nd = nd[0]
    res = {}
    for a in cmd.get_model(f"{obj} and resn {SUG} and not elem H").atom:
        res.setdefault((a.chain, a.resi, a.resn), []).append((a.name, np.array(a.coord)))
    keys = list(res)
    xyz = {k: np.array([c for _, c in res[k]]) for k in keys}
    def close(a, b, cut):
        return np.min(np.linalg.norm(a[:, None] - b[None], axis=2)) <= cut
    start = [k for k in keys if np.min(np.linalg.norm(xyz[k] - nd, axis=1)) <= 2.2]
    seen, q = set(start), deque(start)
    while q:
        u = q.popleft()
        for v in keys:
            if v not in seen and close(xyz[u], xyz[v], 2.0):
                seen.add(v)
                q.append(v)
    return {k: res[k] for k in seen}, start

def report(obj, label, fab):
    t, start = tree(obj)
    if not t:
        print(label, ": no sugars found at chain A 146")
        return t, start
    atoms = np.array([c for k in t for _, c in t[k]])
    dmin = np.min(np.linalg.norm(atoms[:, None] - fab[None], axis=2))
    comp = sorted(k[2] for k in t)
    print(f"{label}: {len(t)} sugars {comp} | min dist to Fab {dmin:.2f} A")
    return t, start

cmd.delete("all")
cmd.load(f"{D}/03_structures/6Q23.cif", "ref")
fab = cmd.get_coords("ref and chain H+L and polymer.protein and not elem H")
t_ref, s_ref = report("ref", "CRYSTAL 6Q23 N146", fab)

for gly in ("G2F", "Man5"):
    for c in ("c1", "c2", "c3"):
        name = f"m_{gly}_{c}"
        cmd.load(f"{D}/04_models/day8_glycoshape/CTRL_6Q23_{gly}_{c}.pdb", name)
        cmd.super(f"{name} and chain A and polymer.protein", "ref and chain A and polymer.protein")
        t_m, s_m = report(name, f"MODEL {gly} {c} N146", fab)
        if s_ref and s_m:
            a = dict(t_ref[s_ref[0]])
            b = dict(t_m[s_m[0]])
            d = [np.linalg.norm(a[n] - b[n]) for n in a if n in b]
            print(f"   first sugar RMSD vs crystal ({len(d)} atoms): {np.sqrt(np.mean(np.square(d))):.2f} A")
