import os, json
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

SPLIT_PANELS = [
    {
        "id": "Panel8A",
        "figure_group": "supp",
        "panel_letter": "B",
        "title": "D1.1 K143N Apo + FNI9 (N143 G2F)",
        "stem": "2026-11-28_Panel8A_Supp_D11_K143N_apo_FNI9_N143_G2F_c1",
        "pdb": os.path.join(APO_DIR, "D11_K143N_ISO_G2F_c1__FNI9_complex.pdb"),
        "asn": "143",
        "glycan": "G2F",
        "fab_label": "FNI9 Fab (9NJ2)",
        "mode_tag": "Apo",
    },
    {
        "id": "Panel8B",
        "figure_group": "supp",
        "panel_letter": "C",
        "title": "D1.1 K143N Apo + FNI9 (N269 G2F)",
        "stem": "2026-11-28_Panel8B_Supp_D11_K143N_apo_FNI9_N269_G2F_c1",
        "pdb": os.path.join(APO_DIR, "D11_K143N_ISO_G2F_c1__FNI9_complex.pdb"),
        "asn": "269",
        "glycan": "G2F",
        "fab_label": "FNI9 Fab (9NJ2)",
        "mode_tag": "Apo",
    },
]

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
    cmd.set("dash_color", "gray20")
    cmd.set("dash_width", 3.0)
    cmd.set("dash_gap", 0.35)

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
    cat = "severe_steric_clash" if (n_20 >= 5 or n_25 >= 15) else ("moderate_steric_contact" if (n_25 >= 1 or n_30 >= 10) else "no_clash")
    short_cat = "severe clash" if cat == "severe_steric_clash" else ("moderate contact" if cat == "moderate_steric_contact" else "no clash")
    return {
        "closest_gly": a1[i], "closest_fab": a2[j],
        "min_dist_A": round(min_d, 2),
        "n_pairs_le_2_0A": n_20, "n_pairs_le_2_5A": n_25, "n_pairs_le_3_0A": n_30,
        "clash_category": cat, "short_category": short_cat,
    }

if not os.path.isfile(METRICS_JSON):
    raise FileNotFoundError(f"Missing {METRICS_JSON}; run render_pymol_structural_panels.py first.")
with open(METRICS_JSON) as jf:
    existing_records = json.load(jf)
kept_records = [r for r in existing_records if r["id"] not in {"Panel8", "Panel8A", "Panel8B"}]

for cfg in SPLIT_PANELS:
    cmd.delete("all")
    cmd.load(cfg["pdb"], "na_obj")
    setup_base_style()

    all_prot_chains = sorted(set(cmd.get_chains("na_obj and polymer.protein")))
    fab_chains = [c for c in all_prot_chains if c not in ("A", "B", "C", "D")]
    fab_sel = "na_obj and chain " + "+".join(fab_chains) + " and polymer.protein"

    cmd.hide("everything", "all")
    cmd.show("cartoon", "na_obj and polymer.protein")
    cmd.color("slate", "na_obj and chain A and polymer.protein")
    cmd.color("gray80", "na_obj and chain B+C+D and polymer.protein")
    cmd.color("cyan", f"na_obj and chain {fab_chains[0]} and polymer.protein")
    if len(fab_chains) > 1:
        cmd.color("palecyan", f"na_obj and chain {fab_chains[1]} and polymer.protein")

    asn = cfg["asn"]
    asn_sel = f"na_obj and chain A and resi {asn}"
    g_chain, bond_len = get_attached_glycan_chain("na_obj", asn)
    gly_sel = f"na_obj and chain {g_chain} and resn {GLYCAN_RES}"

    cmd.show("sticks", f"{asn_sel} and not elem H")
    cmd.color("magenta", f"{asn_sel} and not elem H")
    cmd.show("sticks", f"{gly_sel} and not elem H")
    cmd.color("brightorange", f"{gly_sel} and not elem H")

    m = compute_live_metrics(f"{gly_sel} and not elem H", f"{fab_sel} and not elem H")
    cg, cf = m["closest_gly"], m["closest_fab"]

    # Orient camera so the glycan and nearest Fab residue sit side by side in front of the NA head
    focus_sel = f"{asn_sel} or {gly_sel} or (na_obj and chain {cf[1]} and resi {cf[2]})"
    cmd.orient(focus_sel)
    cmd.zoom(focus_sel, buffer=7.5)

    clean_png = os.path.join(OUT_CLEAN, f"{cfg['stem']}_clean.png")
    cmd.ray(2400, 1800)
    cmd.png(clean_png, dpi=300)
    print(f"Saved CLEAN   -> {clean_png}")

    setup_label_style()
    cmd.label(f"{asn_sel} and name CA", f"'N{asn}'")
    ca_xyz = np.array(cmd.get_coords(f"{asn_sel} and name CA")[0])
    g_atoms = []
    cmd.iterate_state(1, f"{gly_sel} and not elem H", "g_atoms.append((chain, resi, name, x, y, z))", space={"g_atoms": g_atoms})
    tip = max(g_atoms, key=lambda a: np.linalg.norm(np.array([a[3], a[4], a[5]]) - ca_xyz))
    cmd.label(f"na_obj and chain {tip[0]} and resi {tip[1]} and name {tip[2]}", f"'N{asn} {cfg['glycan']}'")
    cmd.label(f"na_obj and chain {cf[1]} and resi {cf[2]} and name CA", f"'{cfg['fab_label']}'")

    g_pt = f"na_obj and chain {cg[1]} and resi {cg[2]} and name {cg[3]}"
    f_pt = f"na_obj and chain {cf[1]} and resi {cf[2]} and name {cf[3]}"
    cmd.distance("gap_dist", g_pt, f_pt)
    cmd.hide("labels", "gap_dist")

    mid_xyz = 0.5 * (np.array(cg[4:7]) + np.array(cf[4:7]))
    cmd.pseudoatom("lbl_status", pos=(mid_xyz + np.array([0.0, 2.5, 2.0])).tolist())
    cmd.label("lbl_status", f"'N{asn}: {m['short_category']} ({m['min_dist_A']:.2f} A)'")

    labeled_png = os.path.join(OUT_LABELED, f"{cfg['stem']}_labeled.png")
    cmd.ray(2400, 1800)
    cmd.png(labeled_png, dpi=300)
    print(f"Saved LABELED -> {labeled_png}")

    kept_records.append({
        "id": cfg["id"],
        "figure_group": cfg["figure_group"],
        "panel_letter": cfg["panel_letter"],
        "title": cfg["title"],
        "mode_tag": cfg["mode_tag"],
        "fab_label": cfg["fab_label"],
        "glycan": cfg["glycan"],
        "align_rmsd_A": None,
        "clean_png": clean_png,
        "labeled_png": labeled_png,
        "sites": [{
            "asn": asn,
            "glycan_chain": g_chain,
            "anchor_bond_A": bond_len,
            "min_dist_A": m["min_dist_A"],
            "n_pairs_le_2_0A": m["n_pairs_le_2_0A"],
            "n_pairs_le_2_5A": m["n_pairs_le_2_5A"],
            "n_pairs_le_3_0A": m["n_pairs_le_3_0A"],
            "clash_category": m["clash_category"],
            "short_category": m["short_category"],
        }],
    })

with open(METRICS_JSON, "w") as jf:
    json.dump(kept_records, jf, indent=2)
print(f"\nUpdated live metrics JSON -> {METRICS_JSON} ({len(kept_records)} panels total)")
