import os, hashlib
import numpy as np
from pymol import cmd

# Configurable project root (avoids hardcoding local usernames before GitHub release)
PROJECT_ROOT = os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project"))
RENUM_PDB = os.path.join(PROJECT_ROOT, "04_models", "day7_alphafold_renum_pdb", "CTRL_6Q23_tetramer_6Q23num.pdb")
REF_CIF   = os.path.join(PROJECT_ROOT, "03_structures", "6Q23.cif")
OUT_DIR   = os.path.join(PROJECT_ROOT, "04_models", "day9_holo_test")
os.makedirs(OUT_DIR, exist_ok=True)

# Both passing Step B1 shortlist sites audited back-to-back under precommitted rules
CANDIDATE_PAIRS = [
    ("198", "200"),
    ("431", "433"),
]
MIN_BARE_CLEARANCE_A = 2.20
MIN_ENV_CLEARANCE_A  = 2.00

def get_coords_arr(sel, state=1):
    raw = cmd.get_coords(sel, state=state)
    if raw is None or len(raw) == 0:
        return None
    return np.asarray(raw, dtype=float)

def safe_dihedral(s1, s2, s3, s4):
    if all(cmd.count_atoms(s) == 1 for s in (s1, s2, s3, s4)):
        return float(cmd.get_dihedral(s1, s2, s3, s4))
    return float("nan")

def audit_backbone_angles(obj_name, chain_id, resi_str, target_aa):
    r = int(resi_str)
    prev_c  = f"{obj_name} and chain {chain_id} and resi {r-1} and name C"
    prev_ca = f"{obj_name} and chain {chain_id} and resi {r-1} and name CA"
    cur_n   = f"{obj_name} and chain {chain_id} and resi {r} and name N"
    cur_ca  = f"{obj_name} and chain {chain_id} and resi {r} and name CA"
    cur_c   = f"{obj_name} and chain {chain_id} and resi {r} and name C"
    next_n  = f"{obj_name} and chain {chain_id} and resi {r+1} and name N"

    phi   = safe_dihedral(prev_c, cur_n, cur_ca, cur_c)
    psi   = safe_dihedral(cur_n, cur_ca, cur_c, next_n)
    omega = safe_dihedral(prev_ca, prev_c, cur_n, cur_ca)

    flags = []
    if np.isnan(phi) or np.isnan(psi) or np.isnan(omega):
        flags.append(f"missing_backbone_dihedral(phi={phi},psi={psi},omega={omega})")
        return phi, psi, omega, flags

    if abs(omega) < 90.0:
        flags.append(f"cis_peptide_bond(omega={omega:.1f})")
    if target_aa == "THR" and phi > 0.0:
        flags.append(f"disfavored_THR_positive_phi(phi={phi:.1f},psi={psi:.1f})")
    elif target_aa == "ASN" and phi > 0.0 and not (25.0 <= phi <= 95.0 and -20.0 <= psi <= 85.0):
        flags.append(f"disfavored_ASN_positive_phi(phi={phi:.1f},psi={psi:.1f})")
    return phi, psi, omega, flags

def build_env_sel(obj_name, chain_id, resi_int):
    # Exclude only target residue and adjacent backbone atoms so side-chain clashes with r-1/r+1 (e.g., N199, K432) are caught
    return (
        f"{obj_name} and not (chain {chain_id} and resi {resi_int}) "
        f"and not (chain {chain_id} and resi {resi_int-1}+{resi_int+1} and name N+CA+C+O) "
        f"and not elem H"
    )

def pick_best_rotamer_and_apply(obj_name, chain_id, resi, mut_aa, fab_xyz, d_ca_fab, check_fab=False, require_faces_fab=False):
    cmd.wizard("mutagenesis")
    cmd.get_wizard().set_mode(mut_aa)
    cmd.select("_mut_target", f"{obj_name} and chain {chain_id} and resi {resi}")
    cmd.get_wizard().do_select("_mut_target")
    n_states = max(1, int(cmd.count_states("mutation")))

    best_state = 1
    if check_fab:
        resi_int = int(resi)
        env_xyz = get_coords_arr(build_env_sel(obj_name, chain_id, resi_int), state=1)
        best_rank = (-1, -1.0, -1.0)
        for st in range(1, n_states + 1):
            sc_xyz = get_coords_arr("mutation and not name N+CA+C+O and not elem H", state=st)
            if sc_xyz is None:
                continue
            d_fab_min = float(np.linalg.norm(sc_xyz[:, None, :] - fab_xyz[None, :, :], axis=2).min())
            d_env_min = float(np.linalg.norm(sc_xyz[:, None, :] - env_xyz[None, :, :], axis=2).min()) if env_xyz is not None else 999.0
            faces_ok = 1
            if require_faces_fab:
                nd2_coords = get_coords_arr("mutation and name ND2", state=st)
                if nd2_coords is None:
                    faces_ok = 0
                else:
                    d_nd2 = float(np.linalg.norm(fab_xyz - nd2_coords[0], axis=1).min())
                    faces_ok = 1 if d_nd2 < d_ca_fab else 0
            clear_both = 1 if (d_fab_min >= MIN_BARE_CLEARANCE_A and d_env_min >= MIN_ENV_CLEARANCE_A and faces_ok == 1) else 0
            rank_key = (clear_both, faces_ok, min(d_fab_min, d_env_min))
            if rank_key > best_rank:
                best_rank = rank_key
                best_state = st
        print(f"  Chain {chain_id}:{resi}->{mut_aa} selected rotamer state {best_state}/{n_states} (clear_both={best_rank[0]}, faces_fab={best_rank[1]}, min_dist={best_rank[2]:.2f} A)")

    cmd.frame(best_state)
    cmd.get_wizard().apply()
    cmd.set_wizard()
    cmd.frame(1)

saved_paths = []
for POS_N, POS_T in CANDIDATE_PAIRS:
    print("\n" + "=" * 72)
    print(f"SCREENING CANDIDATE: POS_N={POS_N} (ASN), POS_T={POS_T} (THR)")
    print("=" * 72)

    cmd.set_wizard()
    cmd.delete("all")
    cmd.frame(1)
    cmd.load(RENUM_PDB, "na_pos")

    # Load and superpose 1G01 FIRST so the full Fab interface is present during rotamer evaluation
    cmd.load(REF_CIF, "ab_ref")
    res = cmd.super(
        "ab_ref and chain A and polymer.protein",
        "na_pos and chain A and polymer.protein"
    )
    cmd.create("fab_h", "ab_ref and chain H and polymer.protein")
    cmd.create("fab_l", "ab_ref and chain L and polymer.protein")
    cmd.delete("ab_ref")
    cmd.alter("fab_h", "chain='1'")
    cmd.alter("fab_l", "chain='2'")
    cmd.sort()

    wt_n_names, wt_t_names = set(), set()
    cmd.iterate(f"na_pos and chain A and resi {POS_N} and name CA", "wt_n_names.add(resn)", space={"wt_n_names": wt_n_names})
    cmd.iterate(f"na_pos and chain A and resi {POS_T} and name CA", "wt_t_names.add(resn)", space={"wt_t_names": wt_t_names})
    wt_n = next(iter(wt_n_names), "UNK").upper()
    wt_t = next(iter(wt_t_names), "UNK").upper()
    assert wt_n != "ASN", f"Position {POS_N} is already ASN in CTRL_6Q23!"
    print(f"Verified starting residues on chain A: pos {POS_N}={wt_n}, pos {POS_T}={wt_t}")

    mut_plan = [(POS_N, "ASN")]
    if wt_t not in ("SER", "THR"):
        mut_plan.append((POS_T, "THR"))
    else:
        print(f"Position {POS_T} is already {wt_t}; keeping native residue to minimize perturbation.")

    hard_failures = []

    # 1. Backbone phi, psi, omega geometry check BEFORE mutagenesis
    for pos, aa in mut_plan:
        phi, psi, omega, bflags = audit_backbone_angles("na_pos", "A", pos, aa)
        print(f"Backbone check A:{pos} (-> {aa}): phi={phi:.1f} deg, psi={psi:.1f} deg, omega={omega:.1f} deg | flags={bflags if bflags else 'OK'}")
        for bf in bflags:
            hard_failures.append(f"Backbone geometry fail at A:{pos} (-> {aa}): {bf}")

    fab_xyz = get_coords_arr("(fab_h or fab_l) and not elem H", state=1)
    ca_n_xyz = get_coords_arr(f"na_pos and chain A and resi {POS_N} and name CA", state=1)[0]
    d_ca_fab = float(np.linalg.norm(fab_xyz - ca_n_xyz, axis=1).min())

    # 2. Apply best rotamer across chains A-D
    for ch in ["A", "B", "C", "D"]:
        for pos, aa in mut_plan:
            pick_best_rotamer_and_apply(
                "na_pos", ch, pos, aa, fab_xyz, d_ca_fab,
                check_fab=(ch == "A"),
                require_faces_fab=(ch == "A" and pos == POS_N)
            )

    # 3. Strict all-atom bare side-chain clearance check on EVERY heavy atom vs BOTH 1G01 Fab and surrounding NA (chain A)
    for pos, aa in mut_plan:
        sc_atoms = []
        cmd.iterate_state(
            1,
            f"na_pos and chain A and resi {pos} and not name N+CA+C+O and not elem H",
            "sc_atoms.append((name, x, y, z))",
            space={"sc_atoms": sc_atoms}
        )
        assert sc_atoms, f"Failed to read mutated side-chain atoms at chain A:{pos} ({aa})!"
        env_xyz_final = get_coords_arr(build_env_sel("na_pos", "A", int(pos)), state=1)

        worst_fab_atom, worst_fab_d, n_22, n_25 = "", 999.0, 0, 0
        worst_env_atom, worst_env_d, n_env20 = "", 999.0, 0
        for aname, ax, ay, az in sc_atoms:
            pt = np.array([ax, ay, az], dtype=float)
            f_dists = np.linalg.norm(fab_xyz - pt, axis=1)
            f_md = float(f_dists.min())
            n_22 += int((f_dists < MIN_BARE_CLEARANCE_A).sum())
            n_25 += int((f_dists <= 2.50).sum())
            if f_md < worst_fab_d:
                worst_fab_d, worst_fab_atom = f_md, aname

            e_dists = np.linalg.norm(env_xyz_final - pt, axis=1)
            e_md = float(e_dists.min())
            n_env20 += int((e_dists < MIN_ENV_CLEARANCE_A).sum())
            if e_md < worst_env_d:
                worst_env_d, worst_env_atom = e_md, aname

        print(f"All-atom bare check A:{pos} ({aa}) -> Fab worst={worst_fab_atom} ({worst_fab_d:.2f} A, <{MIN_BARE_CLEARANCE_A:.1f}A: {n_22}, <=2.5A: {n_25}) | NA env worst={worst_env_atom} ({worst_env_d:.2f} A, <{MIN_ENV_CLEARANCE_A:.1f}A: {n_env20})")
        if worst_fab_d < MIN_BARE_CLEARANCE_A:
            hard_failures.append(f"A:{pos} ({aa}) atom {worst_fab_atom} clashes with 1G01 at {worst_fab_d:.2f} A (< {MIN_BARE_CLEARANCE_A:.2f} A)")
        if worst_env_d < MIN_ENV_CLEARANCE_A:
            hard_failures.append(f"A:{pos} ({aa}) atom {worst_env_atom} clashes with NA environment at {worst_env_d:.2f} A (< {MIN_ENV_CLEARANCE_A:.2f} A)")

    nd2_final = get_coords_arr(f"na_pos and chain A and resi {POS_N} and name ND2", state=1)[0]
    d_nd2_fab = float(np.linalg.norm(fab_xyz - nd2_final, axis=1).min())
    print(f"Final orientation check A:{POS_N} -> CA_dist={d_ca_fab:.2f} A, ND2_dist={d_nd2_fab:.2f} A (faces 1G01: {d_nd2_fab < d_ca_fab})")
    if d_nd2_fab >= d_ca_fab:
        hard_failures.append(f"A:{POS_N} ND2 ({d_nd2_fab:.2f} A) does not face toward 1G01 relative to CA ({d_ca_fab:.2f} A)")

    if hard_failures:
        print(f"REJECTED CANDIDATE N{POS_N}/T{POS_T} (PDB NOT SAVED):")
        for hf in hard_failures:
            print(f"  - {hf}")
    else:
        out_pdb = os.path.join(OUT_DIR, f"CTRL_6Q23_POSCTRL_N{POS_N}_HOLO_1G01_bare.pdb")
        cmd.save(out_pdb, "na_pos or fab_h or fab_l")
        sha = hashlib.sha256(open(out_pdb, "rb").read()).hexdigest()
        saved_paths.append((POS_N, out_pdb))
        print(f"PASSED ALL CHECKS & SAVED {os.path.basename(out_pdb)} | RMSD={res[0]:.3f} A | sha256={sha[:16]}")

print("\n" + "=" * 72)
print(f"STEP B2 SUMMARY: {len(saved_paths)} of {len(CANDIDATE_PAIRS)} candidates passed all backbone + bare side-chain checks.")
for pos_n, pth in saved_paths:
    print(f"  PASS -> N{pos_n}: {pth}")

# Visually load every passing model as its own named object in PyMOL for immediate inspection
if saved_paths:
    cmd.delete("all")
    for idx, (pos_n, pdb_path) in enumerate(saved_paths):
        obj = f"inspect_N{pos_n}"
        cmd.load(pdb_path, obj)
        cmd.hide("everything", obj)
        cmd.show("cartoon", f"{obj} and chain A+1+2")
        cmd.color("slate", f"{obj} and chain A")
        cmd.color("cyan", f"{obj} and chain 1")
        cmd.color("palecyan", f"{obj} and chain 2")
        cmd.show("sticks", f"{obj} and chain A and resi {pos_n}")
        cmd.color("magenta", f"{obj} and chain A and resi {pos_n}")
        if idx < len(saved_paths) - 1:
            cmd.disable(obj)
    last_n = saved_paths[-1][0]
    cmd.zoom(f"(inspect_N{last_n} and chain A and resi {last_n}) or ((inspect_N{last_n} and chain 1+2) within 10 of (inspect_N{last_n} and chain A and resi {last_n}))", buffer=6.0)
    print(f"Loaded {[f'inspect_N{p[0]}' for p in saved_paths]} into PyMOL viewport (toggle objects in the right panel; magenta sticks = mutated ASN, cyan/palecyan = 1G01 Fab).")
