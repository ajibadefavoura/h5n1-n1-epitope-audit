import os, math, json, shutil
import numpy as np
from pymol import cmd

PROJECT_ROOT = os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project"))
APO_DIR      = os.path.join(PROJECT_ROOT, "04_models", "day9_complexes")
OUT_ROOT     = os.path.join(PROJECT_ROOT, "05_results", "part5_models_clashes")
OUT_CLEAN    = os.path.join(OUT_ROOT, "day9_pub_panels_clean")
OUT_LABELED  = os.path.join(OUT_ROOT, "day9_pub_panels_labeled")
os.makedirs(OUT_CLEAN, exist_ok=True)
os.makedirs(OUT_LABELED, exist_ok=True)
METRICS_JSON = os.path.join(OUT_ROOT, "2026-11-28_pymol_panel_live_metrics.json")

GLYCAN_RES = "NAG+NDG+BMA+MAN+GAL+FUC+SIA+NGA+GLC+4YB+UYB+WYB+VMB+2MA+3MA+6MA+0MA+4MA+YMA+0FA+0LB+0GA+4GB+2YB+0SA"
PDB_PATH   = os.path.join(APO_DIR, "D11_K143N_ISO_G2F_c1__1G01_complex.pdb")
STEM       = "2026-11-28_Panel3_D11_K143N_apo_1G01_G2F_c1"
ASN        = "143"

def setup_base_style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("stick_radius", 0.22)
    cmd.set("sphere_scale", 0.38)
    cmd.set("depth_cue", 1)
    cmd.set("fog_start", 0.45)
    cmd.set("transparency_mode", 2)

def setup_label_style():
    cmd.set("label_font_id", 7)
    cmd.set("label_size", 22)
    cmd.set("label_color", "black")
    cmd.set("label_bg_color", "white")
    cmd.set("label_bg_transparency", 0.15)
    cmd.set("label_bg_outline", 1)
    cmd.set("label_connector", 1)
    cmd.set("label_connector_color", "gray30")
    cmd.set("label_connector_width", 2.0)
    cmd.set("label_connector_mode", 0)

def detect_view_matrix_uses_cols():
    cmd.reset()
    cmd.turn("y", 30.0)
    v = cmd.get_view()
    M = np.array(v[:9], dtype=float).reshape(3, 3)
    return bool(M[2, 0] > 0.0)

def get_attached_glycan_chain(obj, asn_resi):
    nd2 = cmd.get_coords(f"{obj} and chain A and resi {asn_resi} and name ND2")
    nd2_xyz = np.array(nd2[0])
    c1_list = []
    cmd.iterate_state(1, f"{obj} and resn {GLYCAN_RES} and name C1", "c1_list.append((chain, x, y, z))", space={"c1_list": c1_list})
    best_ch, best_d = None, 999.0
    for ch, x, y, z in c1_list:
        d = float(np.linalg.norm(nd2_xyz - np.array([x, y, z])))
        if d < best_d:
            best_d, best_ch = d, ch
    return best_ch, round(best_d, 2)

def compute_live_metrics(sel_gly, sel_fab):
    a1, a2 = [], []
    cmd.iterate_state(1, sel_gly, "a1.append((model, chain, resi, name, x, y, z))", space={"a1": a1})
    cmd.iterate_state(1, sel_fab, "a2.append((model, chain, resi, name, x, y, z))", space={"a2": a2})
    c1 = np.array([[p[4], p[5], p[6]] for p in a1])
    c2 = np.array([[p[4], p[5], p[6]] for p in a2])
    dmat = np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmin(dmat), dmat.shape)
    min_d = float(dmat[i, j])
    n_20  = int((dmat <= 2.0).sum())
    n_25  = int((dmat <= 2.5).sum())
    n_30  = int((dmat <= 3.0).sum())
    clash_cat = "severe_steric_clash" if (n_20 >= 5 or n_25 >= 15) else ("moderate_steric_contact" if (n_25 >= 1 or n_30 >= 10) else "no_clash")
    short_cat = "severe clash" if clash_cat == "severe_steric_clash" else ("moderate contact" if clash_cat == "moderate_steric_contact" else "no clash")
    clash_gly_atoms = [a1[idx] for idx in range(len(a1)) if (dmat[idx] <= 2.5).any()]
    return a1[i], a2[j], round(min_d, 2), n_20, n_25, n_30, clash_cat, short_cat, clash_gly_atoms

def fibonacci_sphere(n_pts=300):
    dirs = []
    phi = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_pts):
        y = 1.0 - (i / float(n_pts - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = phi * i
        dirs.append(np.array([math.cos(theta) * r, y, math.sin(theta) * r], dtype=float))
    return dirs

def choose_optimal_camera_basis(gly_pts, occ_pts, ca_xyz, tip_xyz, cg_xyz, cf_xyz):
    stem_vec = tip_xyz - ca_xyz
    stem_unit = stem_vec / (np.linalg.norm(stem_vec) + 1e-9)
    ref_vec = cf_xyz - ca_xyz
    best_score, best_basis, best_stats = None, None, None
    for cam_z in fibonacci_sphere(300):
        proj = ref_vec - np.dot(ref_vec, cam_z) * cam_z
        if np.linalg.norm(proj) < 1e-3:
            continue
        cam_x = proj / np.linalg.norm(proj)
        cam_y = np.cross(cam_z, cam_x)
        cam_y /= np.linalg.norm(cam_y)
        g_u, g_v, g_d = gly_pts @ cam_x, gly_pts @ cam_y, gly_pts @ cam_z
        o_u, o_v, o_d = occ_pts @ cam_x, occ_pts @ cam_y, occ_pts @ cam_z
        du = g_u[:, None] - o_u[None, :]
        dv = g_v[:, None] - o_v[None, :]
        in_front = (o_d[None, :] > g_d[:, None] + 1.2) & ((du * du + dv * dv) < (2.4 ** 2))
        n_occ_gly = int(in_front.any(axis=1).sum())
        stem_broadside = 1.0 - abs(float(np.dot(stem_unit, cam_z)))
        score = (n_occ_gly, -round(stem_broadside, 3))
        if best_score is None or score < best_score:
            best_score = score
            best_basis = (cam_x, cam_y, cam_z)
            best_stats = (n_occ_gly, len(gly_pts), stem_broadside)
    return best_basis, best_stats

cmd.delete("all")
cols_are_cam_axes = detect_view_matrix_uses_cols()
cmd.load(PDB_PATH, "na_obj")
setup_base_style()

all_prot_chains = sorted(set(cmd.get_chains("na_obj and polymer.protein")))
fab_chains = [c for c in all_prot_chains if c not in ("A", "B", "C", "D")]
fab_sel = "na_obj and chain " + "+".join(fab_chains) + " and polymer.protein"

cmd.create("na_neighbors", "na_obj and chain B+C+D and polymer.protein")
cmd.remove("na_obj and chain B+C+D and polymer.protein")

cmd.hide("everything", "all")
cmd.show("cartoon", "na_obj and polymer.protein")
cmd.show("cartoon", "na_neighbors")
cmd.color("slate", "na_obj and chain A and polymer.protein")
cmd.color("gray75", "na_neighbors")
cmd.set("cartoon_transparency", 0.78, "na_neighbors")
cmd.color("cyan", f"na_obj and chain {fab_chains[0]} and polymer.protein")
if len(fab_chains) > 1:
    cmd.color("palecyan", f"na_obj and chain {fab_chains[1]} and polymer.protein")

asn_sel = f"na_obj and chain A and resi {ASN}"
g_chain, anchor_bond = get_attached_glycan_chain("na_obj", ASN)
gly_sel = f"na_obj and chain {g_chain} and resn {GLYCAN_RES}"

cmd.show("sticks", f"{asn_sel} and not elem H")
cmd.color("magenta", f"{asn_sel} and not elem H")
cmd.show("sticks", f"{gly_sel} and not elem H")
cmd.color("brightorange", f"{gly_sel} and not elem H")

cg, cf, min_d, n_20, n_25, n_30, clash_cat, short_cat, clash_atoms = compute_live_metrics(
    f"{gly_sel} and not elem H", f"{fab_sel} and not elem H"
)
if clash_atoms:
    clash_sel = " or ".join(f"(na_obj and chain {a[1]} and resi {a[2]} and name {a[3]})" for a in clash_atoms)
    cmd.show("spheres", clash_sel)
    cmd.color("red", clash_sel)

ca_xyz  = np.array(cmd.get_coords(f"{asn_sel} and name CA")[0])
gly_pts = np.array(cmd.get_coords(f"({gly_sel} or {asn_sel}) and not elem H"))
occ_pts = np.array(cmd.get_coords(f"(na_neighbors or (na_obj and polymer.protein and not {asn_sel})) and name CA+CB+C+N+O"))

g_atoms = []
cmd.iterate_state(1, f"{gly_sel} and not elem H", "g_atoms.append((chain, resi, name, x, y, z))", space={"g_atoms": g_atoms})
tip = max(g_atoms, key=lambda a: np.linalg.norm(np.array([a[3], a[4], a[5]]) - ca_xyz))
tip_xyz = np.array([tip[3], tip[4], tip[5]])

(cam_x, cam_y, cam_z), (n_occ, n_tot, broadside) = choose_optimal_camera_basis(
    gly_pts, occ_pts, ca_xyz, tip_xyz, np.array(cg[4:7]), np.array(cf[4:7])
)

focus_sel = f"{asn_sel} or {gly_sel} or (na_obj and chain {cf[1]} and resi {cf[2]})"
cmd.zoom(focus_sel, buffer=7.5)
v = list(cmd.get_view())
R_cols = np.column_stack([cam_x, cam_y, cam_z])
R_use = R_cols if cols_are_cam_axes else R_cols.T
v[:9] = R_use.ravel().tolist()
cmd.set_view(tuple(v))
cmd.zoom(focus_sel, buffer=7.5)
cmd.clip("slab", 120)

clean_png = os.path.join(OUT_CLEAN, f"{STEM}_clean.png")
cmd.ray(2400, 1800)
cmd.png(clean_png, dpi=300)
print(f"Saved CLEAN   -> {clean_png}")

setup_label_style()
cmd.label(f"{asn_sel} and name CA", f"'N{ASN}'")
cmd.label(f"na_obj and chain {tip[0]} and resi {tip[1]} and name {tip[2]}", f"'N{ASN} G2F'")
cmd.label(f"na_obj and chain {cf[1]} and resi {cf[2]} and name CA", "'1G01 Fab'")

labeled_png = os.path.join(OUT_LABELED, f"{STEM}_labeled.png")
cmd.ray(2400, 1800)
cmd.png(labeled_png, dpi=300)
print(f"Saved LABELED -> {labeled_png}")
print(f"Panel3 G2F live metrics -> min_dist={min_d:.2f} A | <=2.0A={n_20} | <=2.5A={n_25} | <=3.0A={n_30} | cat={clash_cat} | occ={n_occ}/{n_tot}")

# Update Panel3 in live metrics JSON (requires render_pymol_structural_panels.py first)
if not os.path.isfile(METRICS_JSON):
    raise FileNotFoundError(f"Missing {METRICS_JSON}; run render_pymol_structural_panels.py first.")
with open(METRICS_JSON) as f:
    recs = json.load(f)

for r in recs:
    if r["id"] == "Panel3":
        r["title"] = "D1.1 K143N Apo + 1G01 (N143 G2F)"
        r["glycan"] = "G2F"
        r["clean_png"] = clean_png
        r["labeled_png"] = labeled_png
        r["sites"] = [{
            "asn": ASN,
            "glycan_chain": g_chain,
            "anchor_bond_A": anchor_bond,
            "min_dist_A": min_d,
            "n_pairs_le_2_0A": n_20,
            "n_pairs_le_2_5A": n_25,
            "n_pairs_le_3_0A": n_30,
            "clash_category": clash_cat,
            "short_category": short_cat,
        }]

with open(METRICS_JSON, "w") as f:
    json.dump(recs, f, indent=2)
print(f"Updated Panel3 in {METRICS_JSON}")
