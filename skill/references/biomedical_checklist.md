# Biomedical Manuscript & Journal Proof Audit Checklist

Use this domain checklist during Steps 4 and 5 of the `biomed-proof` audit.

## 1. Biological & Scientific Accuracy
- **Factual precision:** Verify enzyme/protein class descriptions (e.g., TIMPs are protease *inhibitors*, not proteases; ligands vs receptors; agonists vs antagonists).
- **Allele & mutant consistency:** Check that mutant characterization (null / knockout / hypomorphic / knockdown / conditional) is stated consistently across Abstract, Results, Discussion, and Methods.
- **Organism nomenclature:**
  - *Zebrafish (`Danio rerio`):* genes italicized lowercase (`csf1ra`, `egr1`); proteins non-italic Title Case (`Csf1ra`, `Egr1`); transgenes `Tg(promoter:reporter)` consistent across text, figures, and Methods.
  - *Mouse (`Mus musculus`):* genes italicized Title Case (`Csf1r`, `Egr1`); proteins non-italic ALL CAPS (`CSF1R`, `EGR1`).
  - *Human (`Homo sapiens`):* genes italicized ALL CAPS (`CSF1R`, `EGR1`); proteins non-italic ALL CAPS.

## 2. Figures, Panels & Legends
- **Visual typography:** Inspect zoomed tiles for dropped letters, missing spaces (`Epicardium1`), misnamed genes/receptors (`IL16R` vs `IL6R`, `ccl39.3` vs `ccl39.5`), wrong species caps (`AXL` among zebrafish genes), and inconsistent cell-type names (`NK-cells` vs `NK-like cells`).
- **Panel-to-text mapping:** Confirm every `(Fig. XD)` or `(Fig. S6E)` matches the exact condition, timepoint, and gene shown in that panel.
- **Legend vs Methods:** Compare `n=` sample sizes, genotypes, ages/stages, and replicates between legends and Methods.
- **Scale bars & axes:** Confirm scale bars are labeled in legends and axis/colorbar units match text.

## 3. Methods, Reagents & Compliance
- **Reagents & buffers:** Check molarities have reagent names (`10 mM HEPES`, not bare `10 mM/`); check buffer typos (`DPBS`, not `DBPS`); check kit names, version numbers, and instrument models (`Zeiss LSM 980`, `ZEN Blue`, `BD FACSAria Fusion`).
- **Missing citations:** Flag *"as previously described."* with no citation.
- **Arithmetic:** Check that per-sample cell counts, cohort sub-groups, or table rows sum to the reported totals (or explicitly explain post-QC filtering).
- **Ethics & legislation:** Check exact statutory names (e.g., UK *Animals (Scientific Procedures) Act 1986*), IRB/IACUC approval statements, and Funding Grant IDs in both Acknowledgements and Funding tables.
- **Public repositories:** Flag GEO, ArrayExpress, GitHub, Zenodo, or Hugging Face links that are missing, placeholder, or marked as needing release before publication.

## 4. Citations & References
- **Semantic citation matching:** Confirm cited papers actually correspond to the software package, method, organ, or pathway being discussed (catch wrong-paper citations from reference-manager auto-complete errors).
- **Bibliographic hygiene:** Check author names/initials, years, bioRxiv/medRxiv preprints mislabeled as journals, e-locators (`.e6` vs `.e1296`), capitalization of proper nouns, stray punctuation, and chronological ordering of multi-year citations.
