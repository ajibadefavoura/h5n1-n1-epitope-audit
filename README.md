# H5N1 Neuraminidase (N1) Epitope Conservation, Glycan Shielding, and Phylogenetic Audit

Computational genomic surveillance, control-calibrated structural glycan modeling, and polytomy-aware ancestral state reconstruction (ASR) of North American clade 2.3.4.4b H5N1 neuraminidase (Eurasian-origin `ea` N1 and North American-origin `am` N1 lineages).

## Quickstart: Screening New N1 Sequences (`scripts/score_new_n1.py`)

System dependency: install MAFFT (`apt-get install mafft`, `brew install mafft`, or `conda install -c bioconda mafft`).

```bash
pip install -r requirements.txt
python3 scripts/score_new_n1.py \
  --input your_new_n1_proteins.fasta \
  --ref reference_tables/ref_6Q23_head.fasta \
  --numbering reference_tables/2026-11-23_numbering_table.csv \
  --footprints reference_tables/2026-11-23_footprint_contacts_4A.csv \
  --outdir scored_output/
```

Outputs:
- `query_qc_log.csv`: length and ambiguity QC audit per input sequence
- `query_footprint_conservation.csv`: residue-level conservation against 6Q23 and source antibody structures
- `query_sequon_prevalence.csv`: cohort-level N-linked glycosylation sequon prevalence
- `query_per_sequence_alerts.csv`: per-accession flags for K143N, N269 sequon, N146 sequon, and 1G01/FNI9 footprint mismatches

## Full Pipeline & Figure Reproduction

1. Install the full Python stack (`pip install -r requirements-full.txt`) plus external binaries (`mafft`, `fasttree`, `iqtree3`, and `pymol` for 3D structural rendering; `librsvg` or `cairosvg` for SVG rasterization).
2. Set `export N1_PROJECT_ROOT=/path/to/unpacked_workspace` and unpack the companion Zenodo archives with exact target paths:

```bash
mkdir -p "$N1_PROJECT_ROOT/02_alignments" "$N1_PROJECT_ROOT/05_results/part3_alignments_numbering" \
         "$N1_PROJECT_ROOT/05_results/part4_footprints_sequons" "$N1_PROJECT_ROOT/05_results/part5_models_clashes" \
         "$N1_PROJECT_ROOT/05_results/part5b_phylo_asr/full/trees"
gunzip -c protein_alignment_n1_all.fasta.gz > "$N1_PROJECT_ROOT/02_alignments/2026-11-23_n1_all_aln.fasta"
tar -xzf structural_models_alphafold_glycoshape.tar.gz -C "$N1_PROJECT_ROOT"
tar -xzf auxiliary_reproduction_inputs.tar.gz -C "$N1_PROJECT_ROOT"
tar -xzf codon_alignments_and_traits_26_subsamples.tar.gz -C "$N1_PROJECT_ROOT/05_results/part5b_phylo_asr"
tar -xzf asr_pastml_treetime_full_runs.tar.gz -C "$N1_PROJECT_ROOT/05_results/part5b_phylo_asr"
tar -xzf phylogenetic_62_rooted_trees.tar.gz -C "$N1_PROJECT_ROOT/05_results/part5b_phylo_asr/full/trees"
tar -xzf curated_accession_tables.tar.gz -C "$N1_PROJECT_ROOT"
cp "$N1_PROJECT_ROOT/curated_accession_tables/2026-11-23_n1_master_with_lineage_genotype.csv" \
   "$N1_PROJECT_ROOT/05_results/part3_alignments_numbering/"
cp "$N1_PROJECT_ROOT/curated_accession_tables/2026-11-29_part5b_verified_nuc_pool.csv" \
   "$N1_PROJECT_ROOT/05_results/part5b_phylo_asr/"
cp reference_tables/2026-11-23_numbering_table.csv "$N1_PROJECT_ROOT/05_results/part3_alignments_numbering/"
cp reference_tables/2026-11-23_footprint_contacts_4A.csv "$N1_PROJECT_ROOT/05_results/part4_footprints_sequons/"
cp results_summary/2026-11-23_*.csv "$N1_PROJECT_ROOT/05_results/part4_footprints_sequons/"
cp results_summary/2026-11-26_*.csv results_summary/2026-11-27_*.csv "$N1_PROJECT_ROOT/05_results/part5_models_clashes/"
cp results_summary/2026-11-29_part5b_*.csv "$N1_PROJECT_ROOT/05_results/part5b_phylo_asr/full/"
```

3. Download the four public RCSB Protein Data Bank structures into `$N1_PROJECT_ROOT/03_structures/`:

```bash
mkdir -p "$N1_PROJECT_ROOT/03_structures"
for pdb in 6Q23 9NJ2 7S0I 6LXJ; do
  curl -sSL "https://files.rcsb.org/download/${pdb}.cif" -o "$N1_PROJECT_ROOT/03_structures/${pdb}.cif"
done
```

4. Run PyMOL scripts with `pymol -cq scripts/<script>.py` (structural panel order: `render_pymol_structural_panels.py` -> `render_fig2c_d11_k143n_g2f.py` -> `render_panel8ab_fni9_split.py`).
5. Rebuild all 10 publication figures (600 DPI PNG, PDF, SVG) locally without Google Drive:

```bash
python3 scripts/generate_manuscript_figures.py --build
```

## Repository Structure
- `notebooks/`: Seven cleaned, sequential analysis notebooks (`01_` through `07_`) covering sequon validation, QC, alignment, GenoFLU-multi genotyping, epitope/sequon statistics, structural modeling, and phylogenetic ASR.
- `scripts/`: Standalone screening CLI (`score_new_n1.py`), PyMOL complex/rendering scripts, local IQ-TREE 3 runner, Track B clade-host auditor, and manuscript figure generator (`generate_manuscript_figures.py`), with checksums in `SCRIPTS_SHA256.txt`.
- `reference_tables/`: Canonical 6Q23 head FASTA, structural numbering crosswalk, and 4.0 A heavy-atom antibody footprint table.
- `data_provenance/`: Curated gzipped NCBI Virus accession tables (`2026-11-23_n1_master_with_lineage_genotype.csv.gz` and `2026-11-29_part5b_verified_nuc_pool.csv.gz`), SHA256 manifests, software versions, and outgroup definitions.
- `results_summary/`: Final tabular results backing all manuscript tables and figures, plus PastML web SVGs.
- `trees/`: Compact archive of all 62 rooted ML phylogenetic trees (`phylogenetic_62_rooted_trees.tar.gz`).

## Software Stack
- Structural modeling and rendering: AlphaFold Server, GlycoShape ReGlyco 0.2.6, PyMOL 3.1.9, FreeSASA, mCSM-AB2
- Alignments and phylogenetics: MAFFT 7.505, native ARM64 IQ-TREE 3.1.4, FastTree 2.2.0 (Double precision), PastML 1.9.52, TreeTime 0.12.1

## Structural and Phylogenetic Conventions
- Canonical numbering: 6Q23 N2-style numbering throughout (`6Q23 269 = 9NJ2 270`; `6Q23 271 = 9NJ2 272`; `143` matches in both).
- Superposed Fab chain IDs: heavy and light chains mapped to chains `1` and `2`.
- Preregistered heavy-atom clash cutoffs: severe clash = `>= 5` atom pairs `<= 2.0 A` or `>= 15` atom pairs `<= 2.5 A`; moderate contact = `>= 1` pair `<= 2.5 A` or `>= 10` pairs `<= 3.0 A`; no clash = `0` pairs `<= 2.5 A` and `< 10` pairs `<= 3.0 A`.
- Phylogenetic ASR: uncollapsed ML trees serve as primary analyses with soft-polytomy parsimony lower bounds and support-collapsed sensitivity checks; SH-aLRT/UFBoot support verified on 100% of nonzero-length internal branches.
- Computational scope: all glycan occupancy, clash, and ddG values represent computational predictions; complex-aware holo grafting was performed for 1G01 only (Z2B3 is apo-only N9 transfer).
