"""Render base clean and labeled PyMOL structural panels for Fig. 2 and Fig. S5.
Run order (via pymol -cq):
  1. pymol -cq scripts/render_pymol_structural_panels.py
  2. pymol -cq scripts/render_fig2c_d11_k143n_g2f.py
  3. pymol -cq scripts/render_panel8ab_fni9_split.py
"""
import os, json
import numpy as np
from pymol import cmd

PROJECT_ROOT = os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project"))
APO_DIR      = os.path.join(PROJECT_ROOT, "04_models", "day9_complexes")
HOLO_DIR     = os.path.join(PROJECT_ROOT, "04_models", "day9_holo_test")
OUT_ROOT     = os.path.join(PROJECT_ROOT, "05_results", "part5_models_clashes")
OUT_CLEAN    = os.path.join(OUT_ROOT, "day9_pub_panels_clean")
OUT_LABELED  = os.path.join(OUT_ROOT, "day9_pub_panels_labeled")
METRICS_JSON = os.path.join(OUT_ROOT, "2026-11-28_pymol_panel_live_metrics.json")

os.makedirs(OUT_CLEAN, exist_ok=True)
os.makedirs(OUT_LABELED, exist_ok=True)

GLYCAN_RES = "NAG+NDG+BMA+MAN+GAL+FUC+SIA+NGA+GLC+4YB+UYB+WYB+VMB+2MA+3MA+6MA+0MA+4MA+YMA+0FA+0LB+0GA+4GB+2YB+0SA"

PANELS = [
    {
        "id": "Panel1",
        "figure_group": "main",
        "panel_letter": "A",
        "title": "CTRL 6Q23 Apo + 1G01 (N146 G2F)",
        "stem": "2026-11-28_Panel1_CTRL_6Q23_apo_1G01_G2F_c1",
        "mode": "single",
        "pdb": os.path.join(APO_DIR, "CTRL_6Q23_G2F_c1__1G01_complex.pdb"),
        "asns": ["146"],
        "glycan": "G2F",
        "fab_label": "1G01 Fab",
        "mode_tag": "Apo",
        "show_dist": False,
    },
    {
        "id": "Panel2",
        "figure_group": "main",
        "panel_letter": "B",
        "title": "CTRL 6Q23 Holo + 1G01 (N146 G2F)",
        "stem": "2026-11-28_Panel2_CTRL_6Q23_holo_1G01_G2F",
        "mode": "single",
        "pdb": os.path.join(HOLO_DIR, "CTRL_6Q23_HOLO_1G01_G2F.pdb"),
        "asns": ["146"],
        "glycan": "G2F",
        "fab_label": "1G01 Fab",
        "mode_tag": "Holo",
        "show_dist": False,
    },
    {
        "id": "Panel3",
        "figure_group": "main",
        "panel_letter": "C",
        "title": "D1.1 K143N Apo + 1G01 (N143 G2F)",
        "stem": "2026-11-28_Panel3_D11_K143N_apo_1G01_G2F_c1",
        "mode": "single",
        "pdb": os.path.join(APO_DIR, "D11_K143N_ISO_G2F_c1__1G01_complex.pdb"),
        "asns": ["143"],
        "glycan": "G2F",
        "fab_label": "1G01 Fab",
        "mode_tag": "Apo",
        "show_dist": False,
    },
    {
        "id": "Panel4",
        "figure_group": "main",
        "panel_letter": "D",
        "title": "D1.1 K143N Holo + 1G01 (N143 G2F)",
        "stem": "2026-11-28_Panel4_D11_K143N_holo_1G01_G2F",
        "mode": "single",
        "pdb": os.path.join(HOLO_DIR, "D11_K143N_ISO_HOLO_1G01_G2F.pdb"),
        "asns": ["143"],
        "glycan": "G2F",
        "fab_label": "1G01 Fab",
        "mode_tag": "Holo",
        "show_dist": False,
    },
    {
        "id": "Panel5",
        "figure_group": "main",
        "panel_letter": "E",
        "title": "D1.1 N269+ Apo + 1G01 (N269 G2F)",
        "stem": "2026-11-28_Panel5_D11_N269POS_apo_1G01_G2F_c1",
        "mode": "single",
        "pdb": os.path.join(APO_DIR, "D11_N269POS_WT_G2F_c1__1G01_complex.pdb"),
        "asns": ["269"],
        "glycan": "G2F",
        "fab_label": "1G01 Fab",
        "mode_tag": "Apo",
        "show_dist": True,
    },
    {
        "id": "Panel6",
        "figure_group": "main",
        "panel_letter": "F",
        "title": "D1.1 N269+ Apo + Z2B3 (N146 G2F)",
        "stem": "2026-11-28_Panel6_D11_N269POS_apo_Z2B3_G2F_c1",
        "mode": "single",
        "pdb": os.path.join(APO_DIR, "D11_N269POS_WT_G2F_c1__Z2B3_complex.pdb"),
        "asns": ["146"],
        "glycan": "G2F",
        "fab_label": "Z2B3 Fab",
        "mode_tag": "Apo",
        "show_dist": False,
    },
    {
        "id": "Panel7",
        "figure_group": "supp",
        "panel_letter": "A",
        "title": "Positive Control N198 Apo Man5 vs 1G01 Fab",
        "stem": "2026-11-28_Panel7_Supp_POSCTRL_N198_apo_vs_1G01_Man5",
        "mode": "superpose_n198",
        "pdb_apo": os.path.join(HOLO_DIR, "CTRL_6Q23_POSCTRL_N198_APO_Man5.pdb"),
        "pdb_holo_bare": os.path.join(HOLO_DIR, "CTRL_6Q23_POSCTRL_N198_HOLO_1G01_bare.pdb"),
        "asns": ["198"],
        "glycan": "Man5",
        "fab_label": "1G01 Fab (CDR-H3)",
        "mode_tag": "Apo vs Holo Fab",
        "show_dist": False,
    },
    {
        "id": "Panel8",
        "figure_group": "supp",
        "panel_letter": "B",
        "title": "D1.1 K143N Apo + FNI9 (N143 & N269 G2F)",
        "stem": "2026-11-28_Panel8_Supp_D11_K143N_apo_FNI9_G2F_c1",
        "mode": "single",
        "pdb": os.path.join(APO_DIR, "D11_K143N_ISO_G2F_c1__FNI9_complex.pdb"),
        "asns": ["143", "269"],
        "glycan": "G2F",
        "fab_label": "FNI9 Fab (9NJ2)",
        "mode_tag": "Apo",
        "show_dist": True,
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
    if nd2 is None or len(nd2) == 0:
        raise RuntimeError(f"Missing chain A:{asn_resi} ND2 in {obj}")
    nd2_xyz = np.array(nd2[0])
    c1_list = []
    cmd.iterate_state(
        1,
        f"{obj} and resn {GLYCAN_RES} and name C1",
        "c1_list.append((chain, x, y, z))",
        space={"c1_list": c1_list},
    )
    best_ch, best_d = None, 999.0
    for ch, x, y, z in c1_list:
        d = float(np.linalg.norm(nd2_xyz - np.array([x, y, z])))
        if d < best_d:
            best_d, best_ch = d, ch
    if best_ch is None or best_d > 2.0:
        raise RuntimeError(f"Could not find covalent glycan chain on A:{asn_resi} (min dist={best_d:.2f} A)")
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
    if n_20 >= 5 or n_25 >= 15:
        cat = "severe_steric_clash"
        short_cat = "severe clash"
    elif n_25 >= 1 or n_30 >= 10:
        cat = "moderate_steric_contact"
        short_cat = "moderate contact"
    else:
        cat = "no_clash"
        short_cat = "no clash"
    return {
        "closest_gly": a1[i],
        "closest_fab": a2[j],
        "min_dist_A": round(min_d, 2),
        "n_pairs_le_2_0A": n_20,
        "n_pairs_le_2_5A": n_25,
        "n_pairs_le_3_0A": n_30,
        "clash_category": cat,
        "short_category": short_cat,
    }

live_records = []

for cfg in PANELS:
    cmd.delete("all")
    setup_base_style()

    if cfg["mode"] == "single":
        if not os.path.exists(cfg["pdb"]):
            print(f"SKIPPING missing PDB: {cfg['pdb']}")
            continue
        cmd.load(cfg["pdb"], "na_obj")
        fab_obj = "na_obj"
        all_prot_chains = sorted(set(cmd.get_chains("na_obj and polymer.protein")))
        fab_chains = [c for c in all_prot_chains if c not in ("A", "B", "C", "D")]
        if not fab_chains:
            raise RuntimeError(f"No Fab chains detected in {cfg['pdb']}")
        fab_sel = "na_obj and chain " + "+".join(fab_chains) + " and polymer.protein"
        align_rmsd = None
    elif cfg["mode"] == "superpose_n198":
        if not (os.path.exists(cfg["pdb_apo"]) and os.path.exists(cfg["pdb_holo_bare"])):
            print(f"SKIPPING missing N198 files for {cfg['id']}")
            continue
        cmd.load(cfg["pdb_apo"], "na_obj")
        cmd.load(cfg["pdb_holo_bare"], "fab_obj")
        aln = cmd.super("na_obj and chain A and polymer.protein", "fab_obj and chain A and polymer.protein")
        align_rmsd = round(float(aln[0]), 4)
        cmd.remove("fab_obj and chain A+B+C+D")
        fab_obj = "fab_obj"
        fab_chains = sorted(set(cmd.get_chains("fab_obj and polymer.protein")))
        fab_sel = "fab_obj and chain " + "+".join(fab_chains) + " and polymer.protein"
    else:
        raise ValueError(f"Unknown mode: {cfg['mode']}")

    cmd.hide("everything", "all")
    cmd.show("cartoon", "na_obj and polymer.protein")
    cmd.show("cartoon", fab_sel)
    cmd.color("slate", "na_obj and chain A and polymer.protein")
    cmd.color("gray80", "na_obj and chain B+C+D and polymer.protein")
    cmd.color("cyan", f"{fab_obj} and chain {fab_chains[0]} and polymer.protein")
    if len(fab_chains) > 1:
        cmd.color("palecyan", f"{fab_obj} and chain {fab_chains[1]} and polymer.protein")

    site_metrics = []
    zoom_parts = []
    all_clash_sels = []

    for asn in cfg["asns"]:
        asn_sel = f"na_obj and chain A and resi {asn}"
        g_chain, bond_len = get_attached_glycan_chain("na_obj", asn)
        gly_sel = f"na_obj and chain {g_chain} and resn {GLYCAN_RES}"

        cmd.show("sticks", f"{asn_sel} and not elem H")
        cmd.color("magenta", f"{asn_sel} and not elem H")
        cmd.show("sticks", f"{gly_sel} and not elem H")
        cmd.color("brightorange", f"{gly_sel} and not elem H")

        m = compute_live_metrics(f"{gly_sel} and not elem H", f"{fab_sel} and not elem H")
        m["asn"] = asn
        m["glycan_chain"] = g_chain
        m["anchor_bond_A"] = bond_len
        site_metrics.append(m)

        c_sel_name = f"clash_{asn}"
        cmd.select(c_sel_name, f"({gly_sel} and not elem H) within 2.5 of ({fab_sel} and not elem H)")
        if cmd.count_atoms(c_sel_name) > 0:
            cmd.show("spheres", c_sel_name)
            cmd.color("red", c_sel_name)
            all_clash_sels.append(c_sel_name)

        zoom_parts.append(asn_sel)
        zoom_parts.append(gly_sel)
        if cfg["show_dist"]:
            cf = m["closest_fab"]
            zoom_parts.append(f"{cf[0]} and chain {cf[1]} and resi {cf[2]}")

    zoom_expr = " or ".join(zoom_parts)
    cmd.zoom(zoom_expr, buffer=8.5 if cfg["show_dist"] else 5.5)

    # 1. Render CLEAN version (no labels)
    clean_png = os.path.join(OUT_CLEAN, f"{cfg['stem']}_clean.png")
    cmd.ray(2400, 1800)
    cmd.png(clean_png, dpi=300)
    print(f"Saved CLEAN   -> {clean_png}")

    # 2. Add 100% live-computed PyMOL labels and render LABELED version
    setup_label_style()

    for idx_s, m in enumerate(site_metrics):
        asn = m["asn"]
        g_chain = m["glycan_chain"]
        asn_sel = f"na_obj and chain A and resi {asn}"
        gly_sel = f"na_obj and chain {g_chain} and resn {GLYCAN_RES}"
        cmd.label(f"{asn_sel} and name CA", f"'N{asn}'")

        ca_xyz = np.array(cmd.get_coords(f"{asn_sel} and name CA")[0])
        g_atoms = []
        cmd.iterate_state(1, f"{gly_sel} and not elem H", "g_atoms.append((chain, resi, name, x, y, z))", space={"g_atoms": g_atoms})
        tip = max(g_atoms, key=lambda a: np.linalg.norm(np.array([a[3], a[4], a[5]]) - ca_xyz))
        cmd.label(f"na_obj and chain {tip[0]} and resi {tip[1]} and name {tip[2]}", f"'N{asn} {cfg['glycan']}'")

        cg, cf = m["closest_gly"], m["closest_fab"]
        if idx_s == 0:
            cmd.label(f"{cf[0]} and chain {cf[1]} and resi {cf[2]} and name CA", f"'{cfg['fab_label']}'")
            cmd.pseudoatom("lbl_na", pos=(ca_xyz + np.array([3.5, -3.5, 0.0])).tolist())
            cmd.label("lbl_na", "'N1 NA (Chain A)'")

        if m["n_pairs_le_2_5A"] > 0:
            lbl_txt = f"{cfg['mode_tag']} {m['short_category']} ({m['min_dist_A']:.2f} A; {m['n_pairs_le_2_0A']} <=2.0 A, {m['n_pairs_le_2_5A']} <=2.5 A)"
            clash_xyz = np.array(cmd.get_coords(f"clash_{asn}")).mean(axis=0)
            pos_xyz = clash_xyz + np.array([0.0, 4.0 + 2.0 * idx_s, 2.0])
        else:
            lbl_txt = f"N{asn}: {m['short_category']} ({m['min_dist_A']:.2f} A)"
            mid_xyz = 0.5 * (np.array(cg[4:7]) + np.array(cf[4:7]))
            pos_xyz = mid_xyz + np.array([0.0, 2.5 + 2.0 * idx_s, 2.0])

        p_name = f"lbl_status_{asn}"
        cmd.pseudoatom(p_name, pos=pos_xyz.tolist())
        cmd.label(p_name, f"'{lbl_txt}'")

        if cfg["show_dist"]:
            g_pt = f"{cg[0]} and chain {cg[1]} and resi {cg[2]} and name {cg[3]}"
            f_pt = f"{cf[0]} and chain {cf[1]} and resi {cf[2]} and name {cf[3]}"
            d_name = f"gap_dist_{asn}"
            cmd.distance(d_name, g_pt, f_pt)
            cmd.hide("labels", d_name)

    labeled_png = os.path.join(OUT_LABELED, f"{cfg['stem']}_labeled.png")
    cmd.ray(2400, 1800)
    cmd.png(labeled_png, dpi=300)
    print(f"Saved LABELED -> {labeled_png}")

    live_records.append({
        "id": cfg["id"],
        "figure_group": cfg["figure_group"],
        "panel_letter": cfg["panel_letter"],
        "title": cfg["title"],
        "mode_tag": cfg["mode_tag"],
        "fab_label": cfg["fab_label"],
        "glycan": cfg["glycan"],
        "align_rmsd_A": align_rmsd,
        "clean_png": clean_png,
        "labeled_png": labeled_png,
        "sites": [
            {
                "asn": m["asn"],
                "glycan_chain": m["glycan_chain"],
                "anchor_bond_A": m["anchor_bond_A"],
                "min_dist_A": m["min_dist_A"],
                "n_pairs_le_2_0A": m["n_pairs_le_2_0A"],
                "n_pairs_le_2_5A": m["n_pairs_le_2_5A"],
                "n_pairs_le_3_0A": m["n_pairs_le_3_0A"],
                "clash_category": m["clash_category"],
                "short_category": m["short_category"],
            }
            for m in site_metrics
        ],
    })

with open(METRICS_JSON, "w") as jf:
    json.dump(live_records, jf, indent=2)
print(f"\nSaved 100% live-computed metrics -> {METRICS_JSON}")
print("Finished rendering clean and labeled versions for all 8 panels.")
