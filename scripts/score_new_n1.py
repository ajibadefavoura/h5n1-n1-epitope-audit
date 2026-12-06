#!/usr/bin/env python3
import argparse, os, re, shutil, subprocess, tempfile
from collections import Counter
import numpy as np
import pandas as pd
from Bio import AlignIO, SeqIO

AA = set("ACDEFGHIKLMNPQRSTVWY")
SEQUON_RE = re.compile(r"(?=(N[ACDEFGHIKLMNQRSTVWY][ST]))")

FP_COLS = [
    "antibody", "source_pdb", "transfer_status", "canonical_6Q23_number",
    "ref_6Q23_aa", "source_structure_aa", "n_usable", "query_consensus",
    "consensus_fraction", "ref_6Q23_match_fraction",
    "source_structure_match_fraction", "counts",
]
SEQ_COLS = ["canonical_6Q23_number", "n_with_sequon", "n_query_total", "prevalence"]
ALERT_COLS = [
    "query_id", "aa143", "K143N_flag", "motif_269_271", "N269_sequon_flag",
    "N146_sequon_flag", "mismatches_1G01_vs_ref6Q23", "mismatches_FNI9_vs_source",
]

def run_mafft(ref_fa, query_fa, out_aln):
    if not shutil.which("mafft"):
        raise SystemExit("ERROR: mafft not found on PATH. Install MAFFT (e.g., apt-get install mafft or conda install -c bioconda mafft).")
    res = subprocess.run(
        ["mafft", "--auto", "--thread", "-1", "--add", query_fa, ref_fa],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"MAFFT failed (rc={res.returncode}):\n{res.stderr[-1200:]}")
    with open(out_aln, "w") as out_f:
        out_f.write(res.stdout)

def main():
    ap = argparse.ArgumentParser(description="Audit new H5N1 N1 sequences for antibody footprint conservation and N-linked sequon alerts.")
    ap.add_argument("--input", required=True, help="Input query N1 protein FASTA")
    ap.add_argument("--ref", required=True, help="Reference 6Q23 head FASTA (single record)")
    ap.add_argument("--numbering", required=True, help="numbering_table.csv with 6Q23_num column")
    ap.add_argument("--footprints", required=True, help="footprint_contacts_4A.csv")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--min_len", type=int, default=380, help="Minimum protein length QC floor")
    ap.add_argument("--max_amb", type=float, default=0.01, help="Max fraction non-standard amino acids")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    ref_rec = next(SeqIO.parse(args.ref, "fasta"))
    ref_header_id = ref_rec.id

    qc_records, qc_log = [], []
    seen_qids = set()
    for rec in SeqIO.parse(args.input, "fasta"):
        s = str(rec.seq).upper().replace("*", "")
        n_amb = sum(c not in AA for c in s)
        frac_amb = (n_amb / len(s)) if len(s) > 0 else 1.0
        reason = "pass"
        if len(s) == 0:
            reason = "empty_seq"
        elif len(s) < args.min_len:
            reason = f"truncated<{args.min_len}aa"
        elif frac_amb >= args.max_amb:
            reason = f"ambiguous>={args.max_amb}"
        qc_log.append({"id": rec.id, "length": len(s), "frac_amb": round(frac_amb, 4), "qc_reason": reason})
        if reason == "pass":
            qid = rec.id
            if qid == ref_header_id or qid in seen_qids:
                qid = f"query_{len(qc_records)+1}_{qid}"
            seen_qids.add(qid)
            qc_records.append((qid, s))

    pd.DataFrame(qc_log, columns=["id", "length", "frac_amb", "qc_reason"]).to_csv(
        os.path.join(args.outdir, "query_qc_log.csv"), index=False
    )
    if not qc_records:
        raise SystemExit("No query sequences passed QC. Inspect query_qc_log.csv.")

    with tempfile.TemporaryDirectory() as tmp:
        q_fa = os.path.join(tmp, "qc_queries.fasta")
        aln_fa = os.path.join(tmp, "aligned.fasta")
        with open(q_fa, "w") as f:
            for qid, s in qc_records:
                f.write(f">{qid}\n{s}\n")
        run_mafft(args.ref, q_fa, aln_fa)
        aln = AlignIO.read(aln_fa, "fasta")

    assert aln[0].id == ref_header_id, f"Expected reference record {ref_header_id} at aln[0], got {aln[0].id}"
    ref_aln = str(aln[0].seq).upper()
    query_recs = [(r.id, str(r.seq).upper()) for r in aln[1:]]
    assert len(query_recs) == len(qc_records), "Aligned query count mismatch!"

    num_df = pd.read_csv(args.numbering, dtype=str).fillna("")
    num_df["6Q23_num"] = num_df["6Q23_num"].str.replace(r"\.0$", "", regex=True).str.strip()
    num_df["col"] = pd.to_numeric(num_df["col"], errors="coerce")
    ordered_6q23 = num_df[(num_df["6Q23_num"] != "") & num_df["col"].notna()].sort_values("col")["6Q23_num"].tolist()
    assert len(ref_aln.replace("-", "")) == len(ordered_6q23), "Reference FASTA length does not match numbering_table.csv!"

    canon2col, col2canon = {}, {}
    k = 0
    for c_idx, ch in enumerate(ref_aln):
        if ch != "-":
            canon2col[ordered_6q23[k]] = c_idx
            col2canon[c_idx] = ordered_6q23[k]
            k += 1

    foot = pd.read_csv(args.footprints, dtype=str, keep_default_na=False).apply(lambda c: c.str.strip())
    foot["canonical_6Q23_number"] = foot["canonical_6Q23_number"].str.replace(r"\.0$", "", regex=True).str.strip()
    foot = foot[foot["mapping_status"] == "mapped"]

    fp_rows = []
    fp_1g01_cols, fp_fni9_cols = [], []
    for _, row in foot.iterrows():
        cnum = row["canonical_6Q23_number"]
        if cnum not in canon2col:
            continue
        col = canon2col[cnum]
        true_6q23_aa = ref_aln[col]
        src_aa = row.get("source_amino_acid", "").strip().upper()
        if row["antibody"] == "1G01" and true_6q23_aa in AA:
            fp_1g01_cols.append((col, true_6q23_aa))
        elif row["antibody"] == "FNI9" and src_aa in AA:
            fp_fni9_cols.append((col, src_aa))

        vals = [qseq[col] for _, qseq in query_recs if qseq[col] in AA]
        if not vals:
            continue
        cnt = Counter(vals)
        tot = sum(cnt.values())
        top_aa, top_n = cnt.most_common(1)[0]
        fp_rows.append({
            "antibody": row["antibody"],
            "source_pdb": row.get("source_pdb", ""),
            "transfer_status": row.get("transfer_status", row.get("contact_status", "")),
            "canonical_6Q23_number": cnum,
            "ref_6Q23_aa": true_6q23_aa,
            "source_structure_aa": src_aa,
            "n_usable": tot,
            "query_consensus": top_aa,
            "consensus_fraction": round(top_n / tot, 4),
            "ref_6Q23_match_fraction": round(cnt.get(true_6q23_aa, 0) / tot, 4) if true_6q23_aa in AA else np.nan,
            "source_structure_match_fraction": round(cnt.get(src_aa, 0) / tot, 4) if src_aa in AA else np.nan,
            "counts": ";".join(f"{a}:{n}" for a, n in sorted(cnt.items())),
        })
    pd.DataFrame(fp_rows, columns=FP_COLS).to_csv(os.path.join(args.outdir, "query_footprint_conservation.csv"), index=False)

    seq_hits = Counter()
    alert_rows = []
    c143 = canon2col.get("143")
    c269, c270, c271 = canon2col.get("269"), canon2col.get("270"), canon2col.get("271")

    for qid, aseq in query_recs:
        aa_chars, cols = [], []
        for idx, ch in enumerate(aseq):
            if ch != "-":
                aa_chars.append(ch)
                cols.append(idx)
        ug = "".join(aa_chars)
        seen = set()
        for m in SEQUON_RE.finditer(ug):
            cnum = col2canon.get(cols[m.start()], f"stalk_or_insertion_col{cols[m.start()]}")
            seen.add(cnum)
        for cnum in seen:
            seq_hits[cnum] += 1

        r143 = aseq[c143] if c143 is not None else "-"
        r269 = aseq[c269] if c269 is not None else "-"
        r270 = aseq[c270] if c270 is not None else "-"
        r271 = aseq[c271] if c271 is not None else "-"
        motif_269 = f"{r269}{r270}{r271}"
        mm_1g01 = sum(1 for col, ref_aa in fp_1g01_cols if aseq[col] in AA and aseq[col] != ref_aa)
        mm_fni9 = sum(1 for col, src_aa in fp_fni9_cols if aseq[col] in AA and aseq[col] != src_aa)

        alert_rows.append({
            "query_id": qid,
            "aa143": r143,
            "K143N_flag": (r143 == "N"),
            "motif_269_271": motif_269,
            "N269_sequon_flag": ("269" in seen),
            "N146_sequon_flag": ("146" in seen),
            "mismatches_1G01_vs_ref6Q23": mm_1g01,
            "mismatches_FNI9_vs_source": mm_fni9,
        })

    seq_rows = [
        {"canonical_6Q23_number": cnum, "n_with_sequon": cnt, "n_query_total": len(query_recs), "prevalence": round(cnt / len(query_recs), 4)}
        for cnum, cnt in sorted(seq_hits.items(), key=lambda x: -x[1])
    ]
    pd.DataFrame(seq_rows, columns=SEQ_COLS).to_csv(os.path.join(args.outdir, "query_sequon_prevalence.csv"), index=False)
    pd.DataFrame(alert_rows, columns=ALERT_COLS).to_csv(os.path.join(args.outdir, "query_per_sequence_alerts.csv"), index=False)
    print(f"Done. Scored {len(query_recs)} QC-passed N1 sequences -> {args.outdir}")

if __name__ == "__main__":
    main()
