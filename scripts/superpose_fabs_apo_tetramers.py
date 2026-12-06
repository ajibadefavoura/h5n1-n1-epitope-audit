import os, glob, csv, re
from pymol import cmd

GLYCO_DIR = os.path.join(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project")), "04_models/day8_glycoshape")
REF_DIR   = os.path.join(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project")), "03_structures")
OUT_DIR   = os.path.join(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project")), "04_models/day9_complexes")
QC_CSV    = os.path.join(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project")), "05_results/part5_models_clashes/2026-11-26_day9_fab_superposition_log.csv")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(QC_CSV), exist_ok=True)

FAB_REFS = [
    ("1G01", os.path.join(REF_DIR, "6Q23.cif"), "A", "H", "L", "direct_N1"),
    ("FNI9", os.path.join(REF_DIR, "9NJ2.cif"), "A", "H", "L", "direct_N1"),
    ("Z2B3", os.path.join(REF_DIR, "6LXJ.cif"), "A", "H", "L", "transferred_from_N9"),
]

pdbs = sorted(glob.glob(os.path.join(GLYCO_DIR, "*.pdb")))
saved_count = 0
qc_rows = []

for pdb_path in pdbs:
    base = os.path.basename(pdb_path)
    if "_partial" in base.lower():
        print(f"SKIPPING partial/excluded build: {base}")
        continue
    stem = os.path.splitext(base)[0]
    m = re.match(r"^(.*)_(Man5|G2F)_(c\d+)$", stem)
    if not m:
        raise ValueError(f"Unexpected filename in day8_glycoshape: {base}")
    model_id, glycan_type, conformer = m.group(1), m.group(2), m.group(3)

    for ab_name, ref_path, ref_na, ref_h, ref_l, t_stat in FAB_REFS:
        cmd.set_wizard()
        cmd.delete("all")
        cmd.load(pdb_path, "na_model")
        existing_chains = set(cmd.get_chains("na_model"))
        if "1" in existing_chains or "2" in existing_chains:
            raise RuntimeError(f"Chain collision in {base}: chains 1 or 2 already exist ({sorted(existing_chains)})")
        cmd.load(ref_path, "ab_ref")
        res = cmd.super(
            f"ab_ref and chain {ref_na} and polymer.protein",
            "na_model and chain A and polymer.protein"
        )
        rmsd = round(float(res[0]), 3)
        n_atoms = int(res[1])
        cmd.create("fab_h", f"ab_ref and chain {ref_h} and polymer.protein")
        cmd.create("fab_l", f"ab_ref and chain {ref_l} and polymer.protein")
        cmd.alter("fab_h", "chain='1'")
        cmd.alter("fab_l", "chain='2'")
        cmd.sort()
        out_name = f"{stem}__{ab_name}_complex.pdb"
        out_pdb = os.path.join(OUT_DIR, out_name)
        cmd.save(out_pdb, "na_model or fab_h or fab_l")
        saved_count += 1
        qc_rows.append([out_name, model_id, glycan_type, conformer, ab_name, os.path.basename(ref_path), t_stat, rmsd, n_atoms, len(existing_chains)])
        print(f"SAVED {out_name} | RMSD={rmsd:.3f} A | aligned_atoms={n_atoms} | NA+glycan_chains={len(existing_chains)}")

with open(QC_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["complex_file", "model_id", "glycan_type", "conformer", "antibody", "ref_cif", "transfer_status", "align_rmsd_A", "aligned_atoms", "n_na_glycan_chains"])
    w.writerows(qc_rows)

print(f"\nDONE: Saved {saved_count} complexes (expected 129). QC CSV written to {QC_CSV}")
