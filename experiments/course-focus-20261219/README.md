# Controlled course experiment

Run `PYTHONPATH=src python experiments/course-focus-20261219/course_focus_ablation.py --output /path/to/new-directory` from repository root. Eight generated focus-pair scenes; six capture conditions; three fixed noise seeds; seven paired methods. Estimated noise-energy correction and a known-variance diagnostic share the same reconstruction; a single-scale undecimated Haar detail comparator tests the role of the focus operator. Inputs are aligned and relative exposure is known. Treat the scene, not the repeated noise draw, as the independent unit.
