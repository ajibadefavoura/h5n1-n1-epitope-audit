import os
import re
import ast
import json
from datetime import datetime
from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project"))).resolve()
RUN_DATE = datetime.now().strftime("%Y-%m-%d")
YM_RE = re.compile(r"^\d{4}-\d{2}$")


class TreeNode:
    __slots__ = ("name", "clades", "parent")

    def __init__(self, name="", parent=None):
        self.name = name
        self.clades = []
        self.parent = parent

    def is_terminal(self):
        return len(self.clades) == 0

    def get_terminals(self):
        out = []
        stack = [self]
        while stack:
            n = stack.pop()
            if not n.clades:
                out.append(n)
            else:
                stack.extend(reversed(n.clades))
        return out

    def find_clades(self, order="preorder"):
        if order == "preorder":
            stack = [self]
            while stack:
                n = stack.pop()
                yield n
                if n.clades:
                    stack.extend(reversed(n.clades))
        elif order == "postorder":
            stack = [(self, False)]
            while stack:
                n, visited = stack.pop()
                if visited:
                    yield n
                else:
                    stack.append((n, True))
                    if n.clades:
                        for ch in reversed(n.clades):
                            stack.append((ch, False))
        else:
            raise ValueError(f"Unsupported traversal order: {order}")

    def common_ancestor(self, tip_names):
        want = set(tip_names)
        term_map = {t.name: t for t in self.get_terminals() if t.name in want}
        if not term_map:
            raise ValueError("None of the requested tip names were found in tree.")
        nodes = list(term_map.values())

        def lineage_from_root(node):
            path = []
            cur = node
            while cur is not None:
                path.append(cur)
                cur = cur.parent
            path.reverse()
            return path

        common = lineage_from_root(nodes[0])
        for nd in nodes[1:]:
            path = lineage_from_root(nd)
            limit = min(len(common), len(path))
            k = 0
            while k < limit and common[k] is path[k]:
                k += 1
            common = common[:k]
        return common[-1]


def read_newick(nwk_path: Path) -> TreeNode:
    text = nwk_path.read_text(encoding="utf-8")
    cleaned = []
    in_sq = False
    in_dq = False
    in_comment = 0
    for ch in text:
        if in_comment:
            if ch == "[":
                in_comment += 1
            elif ch == "]":
                in_comment -= 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            cleaned.append(ch)
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
            cleaned.append(ch)
        elif ch == "[" and not in_sq and not in_dq:
            in_comment = 1
        else:
            cleaned.append(ch)
    s = "".join(cleaned).strip()
    if s.endswith(";"):
        s = s[:-1].strip()

    root = TreeNode()
    cur = root
    i = 0
    n = len(s)

    def read_label_and_len(pos):
        while pos < n and s[pos].isspace():
            pos += 1
        label = ""
        if pos < n and s[pos] in ("'", '"'):
            quote = s[pos]
            pos += 1
            start = pos
            while pos < n and s[pos] != quote:
                pos += 1
            label = s[start:pos]
            if pos < n:
                pos += 1
        else:
            start = pos
            while pos < n and s[pos] not in (",", ")", "(", ":", ";"):
                pos += 1
            label = s[start:pos].strip()
        while pos < n and s[pos].isspace():
            pos += 1
        if pos < n and s[pos] == ":":
            pos += 1
            while pos < n and s[pos] not in (",", ")", ";"):
                pos += 1
        return label, pos

    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            child = TreeNode(parent=cur)
            cur.clades.append(child)
            cur = child
            i += 1
        elif ch == ",":
            if cur.parent is None:
                raise ValueError(f"Unexpected comma in {nwk_path.name} at pos {i}")
            sibling = TreeNode(parent=cur.parent)
            cur.parent.clades.append(sibling)
            cur = sibling
            i += 1
        elif ch == ")":
            if cur.parent is None:
                raise ValueError(f"Unbalanced ')' in {nwk_path.name} at pos {i}")
            cur = cur.parent
            i += 1
            lbl, i = read_label_and_len(i)
            if lbl:
                cur.name = lbl
        else:
            lbl, i = read_label_and_len(i)
            if lbl:
                cur.name = lbl

    if not root.name:
        root.name = "root"
    return root


def detect_drive_root():
    env_override = os.environ.get("N1_DRIVE_ROOT")
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if p.is_dir():
            return p
    cloud = Path.home() / "Library" / "CloudStorage"
    if cloud.is_dir():
        for gd in sorted(cloud.glob("GoogleDrive-*")):
            for sub in ("My Drive/n1_project", "MyDrive/n1_project"):
                cand = gd / sub
                if cand.is_dir():
                    return cand.resolve()
    legacy = Path.home() / "Google Drive" / "My Drive" / "n1_project"
    if legacy.is_dir():
        return legacy.resolve()
    return None


def find_latest_file(roots, rel_dir: str, pattern: str) -> Path:
    candidates = []
    for root in roots:
        if root is None:
            continue
        d = root / rel_dir
        if d.is_dir():
            candidates.extend(d.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"Could not locate {rel_dir}/{pattern} under {roots}")
    candidates = sorted(set(candidates), key=lambda p: (p.name, p.stat().st_mtime))
    return candidates[-1]


def load_metadata(roots):
    master_csv = find_latest_file(roots, "05_results/part3_alignments_numbering", "*_n1_master_with_lineage_genotype.csv")
    pool_csv = find_latest_file(roots, "05_results/part5b_phylo_asr", "*_part5b_verified_nuc_pool.csv")
    print(f"[INPUT] Master CSV : {master_csv}")
    print(f"[INPUT] Pool CSV   : {pool_csv}")

    meta = {}
    master_accs = set()
    m = pd.read_csv(master_csv, dtype=str, low_memory=False).fillna("")
    for _, r in m.iterrows():
        acc = r.get("acc", "").strip()
        if not acc:
            continue
        master_accs.add(acc)
        raw_ym = (r.get("month", "") or r.get("ym", "")).strip()
        meta[acc] = {
            "host_cat": (r.get("host_cat", "").strip().lower() or "unknown"),
            "lineage": r.get("lineage", "").strip(),
            "state": r.get("state", "").strip() or "NA",
            "country": r.get("country", "").strip() or "NA",
            "genotype": r.get("genotype", "").strip() or "unassigned",
            "ym": raw_ym if YM_RE.match(raw_ym) else "",
            "year": r.get("year", "").strip(),
            "strain": r.get("strain", "").strip(),
        }

    p = pd.read_csv(pool_csv, dtype=str, low_memory=False).fillna("")
    acc_col = "acc" if "acc" in p.columns else p.columns[0]
    for _, r in p.iterrows():
        acc = r.get(acc_col, "").strip()
        if not acc:
            continue
        rec = meta.setdefault(acc, {
            "host_cat": "unknown", "lineage": "", "state": "NA",
            "country": "NA", "genotype": "unassigned", "ym": "", "year": "", "strain": ""
        })
        if rec["host_cat"] in ("", "unknown") and r.get("host_cat", "").strip():
            rec["host_cat"] = r.get("host_cat", "").strip().lower()
        if not rec["lineage"] and r.get("lineage", "").strip():
            rec["lineage"] = r.get("lineage", "").strip()
        if rec["state"] in ("", "NA") and r.get("state", "").strip():
            rec["state"] = r.get("state", "").strip()
        if rec["genotype"] in ("", "unassigned") and r.get("genotype", "").strip():
            rec["genotype"] = r.get("genotype", "").strip()
        pool_ym = (r.get("ym", "").strip() or r.get("month", "").strip())
        if acc not in master_accs and not YM_RE.match(rec["ym"]) and YM_RE.match(pool_ym):
            rec["ym"] = pool_ym
        if not rec["year"] and r.get("year", "").strip():
            rec["year"] = r.get("year", "").strip()
        if not rec["strain"] and r.get("strain", "").strip():
            rec["strain"] = r.get("strain", "").strip()

    return meta, master_accs


def parse_strain_host(strain: str) -> str:
    parts = [p.strip() for p in str(strain).split("/") if p.strip()]
    if len(parts) >= 5 and parts[0].upper() == "A":
        return parts[1]
    if len(parts) == 4 and parts[0].upper() == "A":
        return "omitted_WHO_human_format"
    return "unparsed"


def parse_year_fallback(rec: dict) -> str:
    yr = str(rec.get("year", "")).strip()
    m_yr = re.match(r"^((?:19|20)\d{2})(?:\.0+)?$", yr)
    if m_yr:
        return m_yr.group(1)
    parts = [p.strip() for p in str(rec.get("strain", "")).split("/") if p.strip()]
    if parts and re.match(r"^(19|20)\d{2}$", parts[-1]):
        return parts[-1]
    return ""


def load_am4n1_outgroups(roots, tree_tip_names, meta, traits_df):
    outgroups = set()

    if traits_df is not None:
        id_col = next((c for c in ("name", "id", "acc", "tip", "taxon") if c in traits_df.columns), traits_df.columns[0])
        if "is_outgroup" in traits_df.columns:
            outgroups |= set(
                traits_df.loc[traits_df["is_outgroup"].str.strip().str.lower().isin(["true", "1", "yes"]), id_col].str.strip()
            )
        if "lineage" in traits_df.columns:
            outgroups |= set(
                traits_df.loc[~traits_df["lineage"].str.lower().str.contains("am", na=False), id_col].str.strip()
            )

    for root in roots:
        if root is None:
            continue
        og_json = root / "05_results" / "part5b_phylo_asr" / "full" / "subsamples" / "outgroups.json"
        if og_json.is_file():
            data = json.loads(og_json.read_text())
            if isinstance(data, dict):
                for k, v in data.items():
                    kl = k.lower()
                    if "am4n1" in kl or ("am" in kl and "ea" not in kl):
                        if isinstance(v, list):
                            outgroups |= {str(x).strip() for x in v}
                        elif isinstance(v, dict):
                            for sub_v in v.values():
                                if isinstance(sub_v, list):
                                    outgroups |= {str(x).strip() for x in sub_v}
            break

    meta_out = {
        t for t in tree_tip_names
        if meta.get(t, {}).get("lineage", "").lower().startswith("ea")
    }
    return (outgroups | meta_out) & set(tree_tip_names)


def discover_trackb_seeds(roots):
    seed_sources = {}

    # Search strictly inside part5b_phylo_asr/full and exclude any dryrun path
    for root in roots:
        if root is None:
            continue
        full_dir = root / "05_results" / "part5b_phylo_asr" / "full"
        if not full_dir.is_dir():
            continue
        search_bases = [full_dir / "asr_runs", full_dir / "asr", full_dir]
        for base in search_bases:
            if not base.is_dir():
                continue
            for folder in sorted(base.rglob("am4N1_TrackB_K143N_s*__iqtree_full__K143N_state")):
                if not folder.is_dir():
                    continue
                if any("dryrun" in part.lower() for part in folder.parts):
                    continue
                m = re.search(r"_s(\d+)__", folder.name)
                if not m:
                    continue
                seed = int(m.group(1))
                if seed in seed_sources:
                    continue
                for sub in (folder / "pastml", folder):
                    if not sub.is_dir():
                        continue
                    nwks = sorted(sub.glob("named.tree_*_iqtree_rooted.nwk"), key=lambda p: p.stat().st_size, reverse=True)
                    tabs = sorted(sub.glob("combined_ancestral_states.tab"), key=lambda p: p.stat().st_size, reverse=True)
                    if nwks and tabs:
                        seed_sources[seed] = {
                            "mode": "pastml_tab",
                            "nwk": nwks[0],
                            "tab": tabs[0],
                            "root_used": root,
                        }
                        break

    if not seed_sources:
        raise FileNotFoundError(
            "No full-run am4N1_TrackB_K143N PastML outputs found under 05_results/part5b_phylo_asr/full/asr_runs."
        )
    return dict(sorted(seed_sources.items()))


def load_traits_csv(roots, seed: int):
    for root in roots:
        if root is None:
            continue
        p = root / "05_results" / "part5b_phylo_asr" / "full" / "subsamples" / f"am4N1_TrackB_K143N_s{seed}_traits.csv"
        if p.is_file():
            return pd.read_csv(p, dtype=str).fillna("")
    return None


def enrich_meta_from_traits(meta, traits_df, master_accs):
    if traits_df is None:
        return
    id_col = next((c for c in ("name", "id", "acc", "tip", "taxon") if c in traits_df.columns), traits_df.columns[0])
    for _, r in traits_df.iterrows():
        acc = r.get(id_col, "").strip()
        if not acc or acc not in meta:
            continue
        t_ym = r.get("ym", "").strip()
        if acc not in master_accs and not YM_RE.match(meta[acc]["ym"]) and YM_RE.match(t_ym):
            meta[acc]["ym"] = t_ym
        if not meta[acc]["year"] and r.get("year", "").strip():
            meta[acc]["year"] = r.get("year", "").strip()


def extract_gains_from_pastml(nwk_path: Path, tab_path: Path, meta, traits_df, roots):
    tree = read_newick(nwk_path)
    all_tips = [t.name for t in tree.get_terminals()]
    if traits_df is not None:
        assert len(all_tips) == len(traits_df), (
            f"Tree tip count ({len(all_tips)}) in {nwk_path} does not match full traits CSV ({len(traits_df)})."
        )

    outgroups = load_am4n1_outgroups(roots, all_tips, meta, traits_df)

    tab = pd.read_csv(tab_path, sep="\t", dtype=str).fillna("")
    node_col = tab.columns[0]
    val_col = "K143N_state" if "K143N_state" in tab.columns else tab.columns[1]
    node_states = {}
    for nid, grp in tab.groupby(node_col):
        node_states[str(nid).strip()] = set(grp[val_col].str.strip())

    ingroup_tips = [t for t in all_tips if t not in outgroups]
    mrca = tree.common_ancestor(ingroup_tips)
    mrca_states = node_states.get(str(mrca.name).strip(), set())
    if len(mrca_states) != 1:
        raise RuntimeError(f"Unexpected ambiguous ingroup MRCA state in {tab_path}: {mrca_states}")
    anc_state = next(iter(mrca_states))
    all_observed_states = set().union(*node_states.values())
    derived_states = sorted(all_observed_states - {anc_state})
    if len(derived_states) != 1:
        raise RuntimeError(f"Expected 1 derived state in {tab_path}, found {derived_states}")
    der_state = derived_states[0]

    gain_clades = []
    for node in mrca.find_clades(order="preorder"):
        p_st = node_states.get(str(node.name).strip(), set())
        if p_st != {anc_state}:
            continue
        for ch in node.clades:
            c_st = node_states.get(str(ch.name).strip(), set())
            if c_st == {der_state}:
                pos_tips = [
                    t.name for t in ch.get_terminals()
                    if t.name not in outgroups and node_states.get(str(t.name).strip()) == {der_state}
                ]
                sister_tips = [
                    t.name for sib in node.clades if sib is not ch
                    for t in sib.get_terminals()
                    if t.name not in outgroups and node_states.get(str(t.name).strip()) == {anc_state}
                ]
                gain_clades.append((len(pos_tips), str(ch.name or ""), pos_tips, sister_tips))

    gain_clades.sort(key=lambda x: x[0], reverse=True)
    return anc_state, der_state, len(outgroups), len(ingroup_tips), gain_clades


def classify_host_mix(host_counts: Counter) -> str:
    known = {h for h in host_counts if h not in ("unknown", "", "na")}
    has_avian = "avian" in known
    mammals = known - {"avian"}
    has_unknown = any(host_counts.get(u, 0) > 0 for u in ("unknown", "", "na"))
    if not known:
        return "unknown_only"
    if has_avian and not mammals:
        return "avian_and_unknown" if has_unknown else "avian_only"
    if mammals and not has_avian:
        return "mammalian_only"
    return "mixed_avian_and_mammal"


def fmt_counter(cnt: Counter) -> str:
    return "; ".join(f"{k}:{v}" for k, v in cnt.most_common())


def main():
    drive_root = detect_drive_root()
    roots = [PROJECT_ROOT, drive_root]
    print(f"[ROOT] Mac   : {PROJECT_ROOT}")
    print(f"[ROOT] Drive : {drive_root}")

    meta, master_accs = load_metadata(roots)
    asr_csv = find_latest_file(roots, "05_results/part5b_phylo_asr/full", "*_part5b_asr_summary_full.csv")
    asr_df = pd.read_csv(asr_csv)
    print(f"[INPUT] ASR Summary: {asr_csv}")

    seed_sources = discover_trackb_seeds(roots)
    print(f"[DISCOVERED] Full-run Track B PastML seeds: {list(seed_sources.keys())}")

    raw_clade_records = []
    seed_summary_rows = []
    tip_ledger_rows = []
    all_host_cats = set()

    for seed, info in seed_sources.items():
        print(f"\n[SEED {seed} NWK] {info['nwk']}")
        print(f"[SEED {seed} TAB] {info['tab']}")
        traits_df = load_traits_csv(roots, seed)
        enrich_meta_from_traits(meta, traits_df, master_accs)

        anc, der, n_og, n_in, clades = extract_gains_from_pastml(info["nwk"], info["tab"], meta, traits_df, roots)

        asr_row = asr_df[
            (asr_df["lineage"] == "am4N1")
            & (asr_df["dataset_tag"] == f"am4N1_TrackB_K143N_s{seed}")
            & (asr_df["tree_variant"] == "iqtree_full")
            & (asr_df["trait"] == "K143N_state")
        ]
        assert not asr_row.empty, f"Seed {seed} missing from {asr_csv.name}"
        exp_gains = int(asr_row.iloc[0]["pastml_gains_def"])
        exp_top5 = ast.literal_eval(str(asr_row.iloc[0]["gain_cluster_sizes_top5"]))
        obs_sizes = [c[0] for c in clades]
        assert len(clades) == exp_gains, f"Seed {seed} gain mismatch: observed {len(clades)} vs ASR CSV {exp_gains}"
        assert obs_sizes[:len(exp_top5)] == exp_top5, (
            f"Seed {seed} top clade size mismatch: observed {obs_sizes[:len(exp_top5)]} vs ASR CSV {exp_top5}"
        )

        print(
            f"================ Seed {seed} [{info['mode']}] | outgroups={n_og} ingroup={n_in} "
            f"| root={anc} | VERIFIED gains={len(clades)} | sizes={obs_sizes} ================"
        )
        cat_counts = Counter()
        total_k143n = 0

        for rank, (n_tips, node_id, tips, sister_tips) in enumerate(clades, 1):
            total_k143n += n_tips
            hosts = Counter(meta.get(a, {}).get("host_cat", "unknown") for a in tips)
            all_host_cats.update(hosts.keys())
            strain_hosts = Counter(parse_strain_host(meta.get(a, {}).get("strain", "")) for a in tips)
            states = Counter(meta.get(a, {}).get("state", "NA") for a in tips)
            genos = Counter(meta.get(a, {}).get("genotype", "unassigned") for a in tips)

            valid_yms = sorted(y for y in (meta.get(a, {}).get("ym", "") for a in tips) if YM_RE.match(y))
            n_without_ym = n_tips - len(valid_yms)
            fallback_yrs = sorted(yr for yr in (parse_year_fallback(meta.get(a, {})) for a in tips) if yr)

            if valid_yms:
                date_span = f"{valid_yms[0]}..{valid_yms[-1]}"
            elif fallback_yrs:
                date_span = (
                    f"{fallback_yrs[0]} (year only)"
                    if fallback_yrs[0] == fallback_yrs[-1]
                    else f"{fallback_yrs[0]}..{fallback_yrs[-1]} (year only)"
                )
            else:
                date_span = "NA"

            sis_hosts = Counter(meta.get(a, {}).get("host_cat", "unknown") for a in sister_tips)
            host_class = classify_host_mix(hosts)
            cat_counts[host_class] += 1

            rec = {
                "seed": seed,
                "source_mode": info["mode"],
                "clade_rank": rank,
                "pastml_node_id": node_id,
                "n_k143n_tips": n_tips,
                "host_class": host_class,
                "host_counts_dict": dict(hosts),
                "host_breakdown": fmt_counter(hosts),
                "strain_host_breakdown": fmt_counter(strain_hosts),
                "states": fmt_counter(states),
                "genotypes": fmt_counter(genos),
                "date_span": date_span,
                "n_tips_without_ym": n_without_ym,
                "n_sister_neg_tips": len(sister_tips),
                "sister_hosts": fmt_counter(sis_hosts),
                "all_accessions": "; ".join(sorted(tips)),
            }
            raw_clade_records.append(rec)

            for acc in sorted(tips):
                m_rec = meta.get(acc, {})
                tip_ledger_rows.append({
                    "seed": seed,
                    "clade_rank": rank,
                    "clade_size": n_tips,
                    "clade_host_class": host_class,
                    "pastml_node_id": node_id,
                    "acc": acc,
                    "host_cat": m_rec.get("host_cat", "unknown"),
                    "strain_host_token": parse_strain_host(m_rec.get("strain", "")),
                    "state": m_rec.get("state", "NA"),
                    "country": m_rec.get("country", "NA"),
                    "genotype": m_rec.get("genotype", "unassigned"),
                    "ym": m_rec.get("ym", "") or "NA",
                    "year_fallback": parse_year_fallback(m_rec),
                    "strain": m_rec.get("strain", ""),
                })

            print(
                f"  Clade #{rank:2d} (n={n_tips:2d}, node={node_id:10s}) | {host_class:22s} "
                f"| struct=[{rec['host_breakdown']}] | strain_host=[{rec['strain_host_breakdown']}] "
                f"| states=[{rec['states']}] | geno=[{rec['genotypes']}] "
                f"| dates={date_span} (no_ym={n_without_ym}) "
                f"| sister_K143Nneg(n={len(sister_tips)}): [{rec['sister_hosts']}]"
            )

        seed_summary_rows.append({
            "seed": seed,
            "source_mode": info["mode"],
            "n_outgroups": n_og,
            "n_ingroup": n_in,
            "verified_pastml_gains": len(clades),
            "total_k143n_tips_in_gains": total_k143n,
            "avian_only_clades": cat_counts.get("avian_only", 0),
            "avian_and_unknown_clades": cat_counts.get("avian_and_unknown", 0),
            "mammalian_only_clades": cat_counts.get("mammalian_only", 0),
            "mixed_avian_and_mammal_clades": cat_counts.get("mixed_avian_and_mammal", 0),
            "unknown_only_clades": cat_counts.get("unknown_only", 0),
            "all_clade_sizes": str(obs_sizes),
        })
        print(f"  --> Seed {seed} host class counts: {dict(cat_counts)} (total K143N tips={total_k143n})")

    sorted_hosts = sorted(all_host_cats)
    clade_rows_final = []
    for rec in raw_clade_records:
        h_dict = rec.pop("host_counts_dict")
        row = {
            "seed": rec["seed"],
            "source_mode": rec["source_mode"],
            "clade_rank": rec["clade_rank"],
            "pastml_node_id": rec["pastml_node_id"],
            "n_k143n_tips": rec["n_k143n_tips"],
            "host_class": rec["host_class"],
            "host_breakdown": rec["host_breakdown"],
            "strain_host_breakdown": rec["strain_host_breakdown"],
        }
        for h in sorted_hosts:
            row[f"n_host_{h}"] = h_dict.get(h, 0)
        row.update({
            "states": rec["states"],
            "genotypes": rec["genotypes"],
            "date_span": rec["date_span"],
            "n_tips_without_ym": rec["n_tips_without_ym"],
            "n_sister_neg_tips": rec["n_sister_neg_tips"],
            "sister_hosts": rec["sister_hosts"],
            "all_accessions": rec["all_accessions"],
        })
        clade_rows_final.append(row)

    clade_df = pd.DataFrame(clade_rows_final)
    summary_df = pd.DataFrame(seed_summary_rows)
    tips_df = pd.DataFrame(tip_ledger_rows)

    out_dir = PROJECT_ROOT / "05_results" / "part5b_phylo_asr" / "full"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{RUN_DATE}_am4N1_TrackB_K143N_clade_host_audit.csv"
    out_xlsx = out_dir / f"{RUN_DATE}_am4N1_TrackB_K143N_clade_host_audit.xlsx"

    clade_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED CSV ] {out_csv}")

    excel_written = False
    for eng in ("openpyxl", "xlsxwriter"):
        try:
            with pd.ExcelWriter(out_xlsx, engine=eng) as writer:
                clade_df.to_excel(writer, sheet_name="Clade_Host_Breakdown", index=False)
                summary_df.to_excel(writer, sheet_name="Seed_Summary", index=False)
                tips_df.to_excel(writer, sheet_name="All_K143N_Tips", index=False)
            print(f"[SAVED XLSX] {out_xlsx} (engine={eng})")
            excel_written = True
            break
        except ImportError:
            continue
    if not excel_written:
        raise RuntimeError("Install openpyxl (`pip install openpyxl`) to write the Excel workbook.")


if __name__ == "__main__":
    main()
