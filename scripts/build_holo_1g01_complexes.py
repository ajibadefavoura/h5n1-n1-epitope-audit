import os, hashlib
from pymol import cmd

RENUM_DIR = os.path.join(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project")), "04_models/day7_alphafold_renum_pdb")
REF_CIF   = os.path.join(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project")), "03_structures/6Q23.cif")
OUT_DIR   = os.path.join(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project")), "04_models/day9_holo_test")
os.makedirs(OUT_DIR, exist_ok=True)

TARGETS = [
    "CTRL_6Q23",
    "D11_K143N_ISO",
    "D11_N269POS_WT",
    "CTRL_6Q23_NULL_S1",
]

for mid in TARGETS:
    in_pdb = os.path.join(RENUM_DIR, f"{mid}_tetramer_6Q23num.pdb")
    out_pdb = os.path.join(OUT_DIR, f"{mid}_HOLO_1G01_bare.pdb")
    cmd.set_wizard()
    cmd.delete("all")
    cmd.load(in_pdb, "na_bare")
    cmd.load(REF_CIF, "ab_ref")
    res = cmd.super(
        "ab_ref and chain A and polymer.protein",
        "na_bare and chain A and polymer.protein"
    )
    rmsd, n_atoms = float(res[0]), int(res[1])
    cmd.create("fab_h", "ab_ref and chain H and polymer.protein")
    cmd.create("fab_l", "ab_ref and chain L and polymer.protein")
    cmd.alter("fab_h", "chain='1'")
    cmd.alter("fab_l", "chain='2'")
    cmd.sort()
    cmd.save(out_pdb, "na_bare or fab_h or fab_l")
    sha = hashlib.sha256(open(out_pdb, "rb").read()).hexdigest()
    print(f"SAVED {os.path.basename(out_pdb)} | 1G01 super RMSD={rmsd:.3f} A | aligned_atoms={n_atoms} | sha256={sha[:16]}")
