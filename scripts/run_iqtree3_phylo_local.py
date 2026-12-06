import os, re, glob, json, copy, time, shutil, subprocess, traceback
from collections import deque
from Bio import Phylo

PROJECT_ROOT = os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project"))
WORK_ROOT = os.path.join(PROJECT_ROOT, "05_results", "part5b_phylo_asr", "full")
SUB_DIR   = os.path.join(WORK_ROOT, "subsamples")
ALN_DIR   = os.path.join(WORK_ROOT, "alignments")
TREE_DIR  = os.path.join(WORK_ROOT, "trees")
os.makedirs(TREE_DIR, exist_ok=True)

with open(os.path.join(SUB_DIR, "outgroups.json")) as jf:
    OUTGROUPS = json.load(jf)

IQTREE_BIN   = shutil.which("iqtree3") or shutil.which("iqtree2") or shutil.which("iqtree")
FASTTREE_BIN = shutil.which("fasttree") or shutil.which("FastTree")
assert IQTREE_BIN and FASTTREE_BIN, "Missing iqtree or fasttree on PATH. Run: conda activate n1_phylo"

IQTREE_MAX_THREADS = "6"
IQTREE_SEEDS_ORDER = [42, 101, 2026]
IQTREE_TRACK_ORDER = ["ea1N1_TrackB_enriched", "am4N1_TrackB_K143N", "am4N1_TrackA_strat"]

print(f"Using WORK_ROOT      : {WORK_ROOT}")
print(f"Saving trees to      : {TREE_DIR}")
print(f"Using IQ-TREE binary : {IQTREE_BIN} (-T AUTO --threads-max {IQTREE_MAX_THREADS})")
print(f"Using FastTree binary: {FASTTREE_BIN}\n", flush=True)

def count_fasta_seqs(path):
    with open(path) as f:
        return sum(1 for ln in f if ln.startswith(">"))

def parse_support(clade):
    if clade.name and "/" in str(clade.name):
        parts = str(clade.name).split("/")
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            return None, None
    if clade.confidence is not None:
        return None, float(clade.confidence)
    return None, None

def iqtree_finished(prefix):
    log_p = prefix + ".log"
    tf_p  = prefix + ".treefile"
    iq_p  = prefix + ".iqtree"
    if not (os.path.exists(log_p) and os.path.exists(tf_p) and os.path.exists(iq_p)):
        return False
    with open(log_p, "r", errors="replace") as lf:
        return "Total wall-clock time used" in lf.read()

def verify_support_labels(raw_tree, tag):
    inner = [c for c in raw_tree.get_nonterminals() if c != raw_tree.root]
    nonzero = [c for c in inner if (c.branch_length or 0.0) > 1e-5]
    parsed = [(c.name, parse_support(c)) for c in nonzero]
    n_ok = sum(1 for _, (a, u) in parsed if a is not None and u is not None)
    assert len(nonzero) > 0 and n_ok >= 0.9 * len(nonzero), f"Support labels missing on non-zero branches in {tag}: {n_ok}/{len(nonzero)}"
    sample = [lbl for lbl, (a, u) in parsed if a is not None and u is not None][:3]
    print(f"    Verified SH-aLRT/UFBoot labels: {n_ok}/{len(nonzero)} non-zero branches ({len(inner)-len(nonzero)} zero-length duplicate clades) | sample: {sample}", flush=True)

def verify_monophyly_and_root(tree_obj, outgroup_list, expected_tips, label_name):
    t = copy.deepcopy(tree_obj)
    og_set = set(outgroup_list)
    terminals = t.get_terminals()
    assert len(terminals) == expected_tips, f"Tip count mismatch in {label_name}: got {len(terminals)}, expected {expected_tips}"
    present_og = [x for x in terminals if x.name in og_set]
    present_ig = [x for x in terminals if x.name not in og_set]
    assert len(present_og) >= 2 and len(present_ig) >= 5, f"Insufficient outgroup/ingroup tips in {label_name}"

    t.root_with_outgroup(present_ig[0])
    if not t.is_monophyletic(present_og):
        raise RuntimeError(f"STOP: Outgroup is NOT monophyletic in {label_name}! Inspect before rooting.")

    t.root_with_outgroup(present_og)
    for cl in t.find_clades():
        if cl.branch_length is not None and cl.branch_length < 0:
            cl.branch_length = 0.0
    return t, og_set

def strip_internal_labels_and_write(tree_obj, out_nwk):
    t = copy.deepcopy(tree_obj)
    for cl in t.get_nonterminals():
        cl.name = None
        cl.confidence = None
    Phylo.write(t, out_nwk, "newick")

def collapse_before_reroot(raw_iqtree_obj, outgroup_list, expected_tips, ufb_cutoff, alrt_cutoff=None):
    t = copy.deepcopy(raw_iqtree_obj)
    og_set = set(outgroup_list)
    all_names = {x.name for x in t.get_terminals()}
    ig_set = all_names - og_set

    to_collapse = []
    for cl in t.get_nonterminals(order="postorder"):
        if cl == t.root:
            continue
        desc = {x.name for x in cl.get_terminals()}
        if desc == og_set or desc == ig_set or desc.issubset(og_set):
            continue
        alrt, ufb = parse_support(cl)
        fail_ufb  = (ufb is not None) and (ufb < ufb_cutoff)
        fail_alrt = (alrt_cutoff is not None) and (alrt is not None) and (alrt < alrt_cutoff)
        if fail_ufb or fail_alrt:
            to_collapse.append(cl)
    for cl in to_collapse:
        t.collapse(cl)

    t_rooted, _ = verify_monophyly_and_root(t, outgroup_list, expected_tips, f"collapsed_ufb{ufb_cutoff}")
    return t_rooted, len(to_collapse)

PROGRESS_RE = re.compile(
    r"(ModelFinder|Best-fit model|Iteration\s+\d+|LogL:|bootstrap|UFBoot|aLRT|wall-clock|Computing|Generating|Optimizing|Measuring|Testing\s+\d+|BEST NUMBER OF THREADS|^\s*\d+\s+[A-Z0-9+_]+\s+-?\d)",
    re.IGNORECASE,
)

def run_iqtree_streaming(cmd, tag):
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    tail_buf = deque(maxlen=50)
    last_print = time.time()
    for raw_line in proc.stdout:
        line = raw_line.rstrip()
        if not line:
            continue
        tail_buf.append(line)
        now = time.time()
        if PROGRESS_RE.search(line) or (now - last_print >= 30):
            print(f"    [IQ-TREE] {line}", flush=True)
            last_print = now
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"IQ-TREE failed on {tag} (rc={rc}):\n" + "\n".join(tail_buf))

t_all = time.time()
alns = sorted(a for a in glob.glob(os.path.join(ALN_DIR, "*_clean.aln.fasta")) if "_prot_clean.aln.fasta" not in a)
aln_by_tag = {os.path.basename(a).replace("_clean.aln.fasta", ""): a for a in alns}

iq_queue = []
for track in IQTREE_TRACK_ORDER:
    for sd in IQTREE_SEEDS_ORDER:
        t_key = f"{track}_s{sd}"
        if t_key in aln_by_tag:
            iq_queue.append((t_key, aln_by_tag[t_key]))

total_alns = len(alns)
total_iq   = len(iq_queue)
assert total_alns == 26, f"Expected 26 alignments, found {total_alns}"
assert total_iq == 9, f"Expected 9 IQ-TREE targets, found {total_iq}"

print(f"Verified queue: {total_alns} FastTree builds first, then {total_iq} IQ-TREE builds (fastest first).\n", flush=True)
failures = []

print("=== STAGE 1: All 26 FastTree Builds ===", flush=True)
for idx, aln in enumerate(alns, 1):
    tag = os.path.basename(aln).replace("_clean.aln.fasta", "")
    lin_key = "am4N1" if tag.startswith("am4N1") else "ea1N1"
    og_list = OUTGROUPS[lin_key]
    n_expected = count_fasta_seqs(aln)
    ft_rooted = os.path.join(TREE_DIR, f"{tag}_fasttree_rooted.nwk")
    if os.path.exists(ft_rooted):
        print(f"  [{idx:2d}/{total_alns}] Skipping completed FastTree -> {tag}", flush=True)
        continue
    try:
        ft_raw = os.path.join(TREE_DIR, f"{tag}_fasttree_raw.nwk")
        t0 = time.time()
        print(f"  [{idx:2d}/{total_alns} | {100.0*(idx-1)/total_alns:5.1f}%] Running FastTree -> {tag} (n={n_expected})", flush=True)
        res_ft = subprocess.run([FASTTREE_BIN, "-gtr", "-nt", aln], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res_ft.returncode != 0 or not res_ft.stdout.strip():
            raise RuntimeError(f"FastTree failed on {tag}:\n{res_ft.stderr[-1000:]}")
        with open(ft_raw, "w") as out_f:
            out_f.write(res_ft.stdout)
        t_raw_ft = Phylo.read(ft_raw, "newick")
        t_ft, _ = verify_monophyly_and_root(t_raw_ft, og_list, n_expected, os.path.basename(ft_raw))
        strip_internal_labels_and_write(t_ft, ft_rooted)
        print(f"    Verified monophyletic outgroup (tips={n_expected}, {time.time()-t0:.1f}s) -> {os.path.basename(ft_rooted)}", flush=True)
    except Exception as exc:
        failures.append((f"FastTree:{tag}", str(exc)))
        print(f"    ERROR on FastTree {tag}: {exc}", flush=True)
        traceback.print_exc()

print("\n=== STAGE 2: All 9 IQ-TREE Builds (Fastest First: ea1 Track B -> am4 Track B -> am4 Track A) ===", flush=True)
for iq_idx, (tag, aln) in enumerate(iq_queue, 1):
    seed = int(tag.rsplit("_s", 1)[-1])
    lin_key = "am4N1" if tag.startswith("am4N1") else "ea1N1"
    og_list = OUTGROUPS[lin_key]
    n_expected = count_fasta_seqs(aln)
    iq_rooted = os.path.join(TREE_DIR, f"{tag}_iqtree_rooted.nwk")
    last_col  = os.path.join(TREE_DIR, f"{tag}_iqtree_ufb95_alrt80_rooted.nwk")

    if os.path.exists(iq_rooted) and os.path.exists(last_col):
        print(f"  [{iq_idx}/{total_iq}] Skipping completed IQ-TREE -> {tag}", flush=True)
        continue

    try:
        prefix = os.path.join(TREE_DIR, f"{tag}_iqtree")
        treefile_path = f"{prefix}.treefile"
        iqtree_rpt    = f"{prefix}.iqtree"
        t0 = time.time()

        if iqtree_finished(prefix):
            print(f"  [{iq_idx}/{total_iq}] Reusing completed IQ-TREE search outputs -> {tag}", flush=True)
        else:
            cmd = [
                IQTREE_BIN,
                "-s", aln,
                "-m", "MFP",
                "-B", "1000",
                "--alrt", "1000",
                "-T", "AUTO",
                "--threads-max", IQTREE_MAX_THREADS,
                "-seed", str(seed),
                "-o", og_list[0],
                "--prefix", prefix,
            ]
            print(f"  [{iq_idx}/{total_iq} | {100.0*(iq_idx-1)/total_iq:5.1f}%] Starting IQ-TREE -> {tag}", flush=True)
            print("    CMD:", " ".join(cmd), flush=True)
            run_iqtree_streaming(cmd, tag)

        iq_log = open(iqtree_rpt).read() if os.path.exists(iqtree_rpt) else ""
        mod_m = re.search(r"Best-fit model according to BIC:\s*(.+)", iq_log)
        best_mod = mod_m.group(1).strip() if mod_m else "UNKNOWN"

        t_iq_raw = Phylo.read(treefile_path, "newick")
        verify_support_labels(t_iq_raw, tag)
        t_iq_rooted, _ = verify_monophyly_and_root(t_iq_raw, og_list, n_expected, os.path.basename(treefile_path))
        strip_internal_labels_and_write(t_iq_rooted, iq_rooted)
        elapsed_hr = (time.time() - t_all) / 3600.0
        print(f"    Completed IQ-TREE {iq_idx}/{total_iq} ({100.0*iq_idx/total_iq:.1f}%) | tips={n_expected} | model={best_mod} | tree_time={(time.time()-t0)/60:.1f} min | total_elapsed={elapsed_hr:.2f} hr", flush=True)

        for label, ufb_c, alrt_c in [
            ("ufb70",        70, None),
            ("ufb95",        95, None),
            ("ufb95_alrt80", 95, 80),
        ]:
            t_col, n_col = collapse_before_reroot(t_iq_raw, og_list, n_expected, ufb_c, alrt_c)
            col_path = os.path.join(TREE_DIR, f"{tag}_iqtree_{label}_rooted.nwk")
            strip_internal_labels_and_write(t_col, col_path)
            print(f"    Saved {label} ({n_col} weak nodes collapsed before reroot, tips={len(t_col.get_terminals())}) -> {os.path.basename(col_path)}", flush=True)
    except Exception as exc:
        failures.append((f"IQ-TREE:{tag}", str(exc)))
        print(f"    ERROR on IQ-TREE {tag}: {exc}", flush=True)
        traceback.print_exc()

if failures:
    print(f"\nFINISHED WITH {len(failures)} FAILURE(S):")
    for k, msg in failures:
        print(f"  - {k}: {msg}")
    raise SystemExit(1)

print(f"\nALL STEP 6 TREES COMPLETE (100.0%) in {(time.time()-t_all)/3600:.2f} hours.")
