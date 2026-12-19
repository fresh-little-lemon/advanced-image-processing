# Multi-focus fusion under exposure and noise: course study

Inputs are registered RGB image pairs. Exposure A defines the output scale.
This is not HDR or registration. Calculations are in linear light; the
author-aligned GFF implementation uses its encoded intensity convention.

The candidate extends existing cross-fitted Laplacian fusion. The three
ablation bits represent exposure alignment, clipping-aware shared support and
cross-fitted noise correction respectively. 001 is the previous cross-fit
method. The validity map uses only observed input levels.

Comparisons include the Nayar–Nakagawa sum-modified-Laplacian focus measure
with hard selection; Li et al.'s two-layer guided filtering (GFF) with
author-aligned and continuous Python reimplementations; GFF with the same
exposure alignment; and Burt–Kolczynski's gradient pyramid (independent RGB
adaptation).

MFI-WHU (Zhang et al., Information Fusion 2021, DOI 10.1016/j.inffus.2020.08.022)
provides photo-derived focus pairs and all-clear references. MFFW2 has real
multiple-focus inputs; stability relative to the same method's clean output is
not accuracy. No upstream photographs are committed here. The dataset hashes,
persistent splits and acquisition instructions are under data/manifests/.

Run from the repository root:

    python scripts/fetch_multifocus_data.py --data-root ../multifocus_data
    PYTHONPATH=src python -m unittest discover -s tests
    PYTHONPATH=src python -m unittest discover -s experiments/course-focus-night -p 'test_*.py'
    python experiments/course-focus-night/benchmark.py --split dev --data ../multifocus_data --output ../run-dev
    python experiments/course-focus-night/benchmark.py --split test --data ../multifocus_data --output ../run-test
    python experiments/course-focus-night/summarize.py ../run-test/metrics.csv --output ../run-test/summary.json
    python experiments/course-focus-night/benchmark.py --split external --data ../multifocus_data --output ../run-external --methods 111 001 gff_linear gff_gain sml pyramid --conditions clean noise_b dark_b_noise bright_b_noise

Each run records input/config/source identities and per-scene metrics. Apply
gain before additive noise and clamp pixels to [0,1]. All methods receive
identical noise realizations. Report means and paired bootstrap intervals with
the scene as the resampling unit.

## Development selection and frozen test

The hard clipping override in the initial design is retained as an ablation.
The refined design computes gain from 11×11 pooled luminance using a log-gain
deadband, applies clipped-response support only when exposure B is brighter,
and treats a saturated B channel as a lower bound rather than forcing a
whole-pixel weight switch. The r100/r101/r110/r111 labels represent the four
refined variants. gff_gain_r uses the same refined gain but no other modules.

Freeze configuration on development outputs before accessing held-out test
results. Run select_candidate.py on the completed disjoint method groups
(or a single full development run). The rule is equal-weight mean PSNR over
four exposure stress conditions, guarded by <=0.20 dB mean loss over the five
no-gain conditions relative to 001, with a 0.05 dB minimum increase to select
the next candidate. Retain all variants in the frozen test; test outcomes do
not change the selected method.
