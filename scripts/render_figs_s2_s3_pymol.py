import os
import csv
import json
import numpy as np
from pymol import cmd

PROJECT_ROOT = os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project"))
STR_DIR = os.path.join(PROJECT_ROOT, "03_structures")
RENUM_DIR = os.path.join(PROJECT_ROOT, "04_models", "day7_alphafold_renum_pdb")
FOOT_CSV = os.path.join(
    PROJECT_ROOT, "05_results", "part4_footprints_sequons", "2026-11-23_footprint_contacts_4A.csv"
)
OUT_TMP = os.path.join(PROJECT_ROOT, "05_results", "08_manuscript_figures_final", "_pymol_staging")
os.makedirs(OUT_TMP, exist_ok=True)

METRICS_OUT = os.path.join(OUT_TMP, "figs_s2_s3_pymol_metrics.json")


def load_z2b3_contacts_from_csv(csv_path):
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing footprint contacts CSV: {csv_path}")
    mapped, ambig = [], []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("antibody", "").strip() != "Z2B3":
                continue
            res_num = row.get("source_residue_number", "").strip()
            if not res_num:
                continue
            status = row.get("mapping_status", "").strip().lower()
            if status == "mapped":
                if res_num not in mapped:
                    mapped.append(res_num)
            else:
                if res_num not in ambig:
                    ambig.append(res_num)
    if not mapped:
        raise RuntimeError(f"No mapped Z2B3 residues found in {csv_path}")
    return mapped, ambig


def apply_journal_style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("orthoscopic", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.24)
    cmd.set("stick_radius", 0.22)
    cmd.set("sphere_scale", 0.36)
    cmd.set("depth_cue", 1)
    cmd.set("fog_start", 0.50)


def render_fig_s2():
    cif_6q23 = os.path.join(STR_DIR, "6Q23.cif")
    cif_6lxj = os.path.join(STR_DIR, "6LXJ.cif")
    for p in (cif_6q23, cif_6lxj):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing crystal structure for Fig S2: {p}")

    z2b3_mapped, z2b3_ambig = load_z2b3_contacts_from_csv(FOOT_CSV)

    cmd.reinitialize()
    apply_journal_style()

    cmd.load(cif_6q23, "raw_6q23")
    cmd.load(cif_6lxj, "raw_6lxj")

    cmd.create("n1_A", "raw_6q23 and chain A and polymer.protein")
    cmd.create("n9_A", "raw_6lxj and chain A and polymer.protein")
    cmd.delete("raw_6q23")
    cmd.delete("raw_6lxj")

    # Match cross-subtype superposition method used in day9_batch_superpose_fabs.py
    aln_res = cmd.super("n9_A", "n1_A")
    rmsd_val = round(float(aln_res[0]), 3)
    n_atoms = int(aln_res[1])

    cmd.hide("everything", "all")
    cmd.show("cartoon", "n1_A or n9_A")

    cmd.set_color("slate_n1", [0.48, 0.50, 0.82])
    cmd.set_color("coral_n9", [0.88, 0.48, 0.37])
    cmd.set_color("teal_map", [0.00, 0.65, 0.65])
    cmd.set_color("mag_ambig", [0.85, 0.01, 0.41])

    cmd.color("slate_n1", "n1_A")
    cmd.color("coral_n9", "n9_A")
    cmd.set("cartoon_transparency", 0.18, "n1_A")
    cmd.set("cartoon_transparency", 0.22, "n9_A")

    mapped_sel = "n9_A and (" + " or ".join(f"resi {r}" for r in z2b3_mapped) + ")"
    cmd.show("sticks", f"({mapped_sel}) and not name C+O+N")
    cmd.color("teal_map", mapped_sel)
    cmd.set("stick_radius", 0.20, mapped_sel)

    if z2b3_ambig:
        ambig_sel = "n9_A and (" + " or ".join(f"resi {r}" for r in z2b3_ambig) + ")"
        loop340_sel = "n9_A and resi 340-347"
        cmd.color("mag_ambig", loop340_sel)
        cmd.show("sticks", f"({ambig_sel}) and not name C+O+N")
        cmd.show("spheres", f"({ambig_sel}) and name CA")
        cmd.color("mag_ambig", ambig_sel)
        cmd.set("sphere_scale", 0.55, ambig_sel)
        cmd.set("stick_radius", 0.26, ambig_sel)

    cmd.orient("n1_A or n9_A")
    cmd.turn("x", -15)
    cmd.turn("y", 20)
    cmd.zoom("n1_A or n9_A", buffer=3.5)

    out_png = os.path.join(OUT_TMP, "FigS2_clean_pymol.png")
    cmd.ray(2400, 1800)
    cmd.png(out_png, dpi=600)
    print(
        f"[PyMOL FigS2] RMSD={rmsd_val:.3f} A ({n_atoms} atoms) | "
        f"mapped={len(z2b3_mapped)} ambig={z2b3_ambig} -> {out_png}"
    )
    return {
        "clean_png": out_png,
        "rmsd_A": rmsd_val,
        "aligned_atoms": n_atoms,
        "n_mapped_z2b3": len(z2b3_mapped),
        "mapped_z2b3": z2b3_mapped,
        "ambiguous_340loop": z2b3_ambig,
    }


def orient_tetramer_top_down(obj_name):
    centroids = []
    for ch in ("A", "B", "C", "D"):
        coords = cmd.get_coords(f"{obj_name} and chain {ch} and polymer.protein and name CA")
        if coords is not None and len(coords) > 0:
            centroids.append(np.mean(coords, axis=0))
    if len(centroids) != 4:
        cmd.orient(obj_name)
        return

    pts = np.vstack(centroids)
    center = pts.mean(axis=0)
    centered = pts - center
    _, _, vt = np.linalg.svd(centered)
    normal = vt[-1]
    normal = normal / np.linalg.norm(normal)

    x_axis = centered[0] - np.dot(centered[0], normal) * normal
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    rot = np.vstack([x_axis, y_axis, normal])
    if np.linalg.det(rot) < 0:
        rot[2] = -rot[2]

    cmd.orient(obj_name)
    cur_view = list(cmd.get_view())
    rot_t = rot.T
    new_view = [
        float(rot_t[0, 0]), float(rot_t[0, 1]), float(rot_t[0, 2]),
        float(rot_t[1, 0]), float(rot_t[1, 1]), float(rot_t[1, 2]),
        float(rot_t[2, 0]), float(rot_t[2, 1]), float(rot_t[2, 2]),
        cur_view[9], cur_view[10], cur_view[11],
        float(center[0]), float(center[1]), float(center[2]),
        cur_view[15], cur_view[16], cur_view[17],
    ]
    cmd.set_view(new_view)
    cmd.zoom(obj_name, buffer=4.0)


def render_fig_s3():
    af_pdb = os.path.join(RENUM_DIR, "CTRL_6Q23_tetramer_6Q23num.pdb")
    cif_6q23 = os.path.join(STR_DIR, "6Q23.cif")
    for p in (af_pdb, cif_6q23):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing structure for Fig S3: {p}")

    cmd.reinitialize()
    apply_journal_style()

    cmd.load(cif_6q23, "raw_exp")
    cmd.load(af_pdb, "raw_af")

    cmd.create("exp_tet", "raw_exp and ((chain A+B+C+D and polymer.protein) or resn CA)")
    cmd.create("af_tet", "raw_af and ((chain A+B+C+D and polymer.protein) or resn CA)")
    cmd.delete("raw_exp")
    cmd.delete("raw_af")

    exp_chains = sorted(set(cmd.get_chains("exp_tet and polymer.protein")))
    af_chains = sorted(set(cmd.get_chains("af_tet and polymer.protein")))
    if len(exp_chains) != 4 or len(af_chains) != 4:
        raise RuntimeError(
            f"Expected 4 protein chains in both structures for Fig S3; got exp={exp_chains}, af={af_chains}"
        )

    cmd.create("tmp_af_A", "af_tet and chain A and polymer.protein and name CA")
    cmd.create("tmp_exp_A", "exp_tet and chain A and polymer.protein and name CA")
    mono_res = cmd.align("tmp_af_A", "tmp_exp_A")
    mono_rmsd = round(float(mono_res[0]), 3)
    mono_atoms = int(mono_res[1])
    cmd.delete("tmp_af_A")
    cmd.delete("tmp_exp_A")

    tet_res = cmd.align(
        "af_tet and polymer.protein and name CA",
        "exp_tet and polymer.protein and name CA",
    )
    tet_rmsd = round(float(tet_res[0]), 3)
    tet_atoms = int(tet_res[1])

    cmd.hide("everything", "all")
    cmd.show("cartoon", "(exp_tet or af_tet) and polymer.protein")

    cmd.set_color("steel_af", [0.17, 0.42, 0.69])
    cmd.set_color("gray_exp", [0.76, 0.78, 0.81])
    cmd.set_color("amber_ca", [0.90, 0.62, 0.00])
    cmd.set_color("crimson_ca", [0.80, 0.20, 0.20])

    cmd.color("steel_af", "af_tet and polymer.protein")
    cmd.color("gray_exp", "exp_tet and polymer.protein")
    cmd.set("cartoon_transparency", 0.25, "exp_tet and polymer.protein")

    cmd.show("spheres", "af_tet and resn CA")
    cmd.color("amber_ca", "af_tet and resn CA")
    cmd.set("sphere_scale", 0.95, "af_tet and resn CA")

    cmd.show("spheres", "exp_tet and resn CA")
    cmd.color("crimson_ca", "exp_tet and resn CA")
    cmd.set("sphere_scale", 0.70, "exp_tet and resn CA")

    orient_tetramer_top_down("af_tet")

    out_png = os.path.join(OUT_TMP, "FigS3_clean_pymol.png")
    cmd.ray(2400, 2400)
    cmd.png(out_png, dpi=600)
    print(
        f"[PyMOL FigS3] Monomer Ca RMSD={mono_rmsd:.3f} A ({mono_atoms} atoms) | "
        f"Tetramer Ca RMSD={tet_rmsd:.3f} A ({tet_atoms} atoms) -> {out_png}"
    )
    return {
        "clean_png": out_png,
        "monomer_ca_rmsd_A": mono_rmsd,
        "monomer_ca_atoms": mono_atoms,
        "tetramer_ca_rmsd_A": tet_rmsd,
        "tetramer_ca_atoms": tet_atoms,
    }


def main():
    metrics = {
        "FigS2": render_fig_s2(),
        "FigS3": render_fig_s3(),
    }
    with open(METRICS_OUT, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[PyMOL] Saved live metrics -> {METRICS_OUT}")


main()
