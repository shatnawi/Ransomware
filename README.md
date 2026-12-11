# Ransomware
Ransomware Detection with Supervised Learning and Variational Autoencoders: A Controlled Evaluation This repository contains the evaluation code and saved numerical evidence accompanying the manuscript by Raneem H. Jararwah, Ahmed S. Shatnawi, and Muhannad Q. Quwaider. 
#Experiment scripts
`run_experiments.py` contains the core supervised learners, MSE VAE, feature selection, grouping, and evaluation functions. It is a new reference implementation, not the unavailable original code of a prior study.
`matched_riss.py` evaluates the matched mutual-information logistic baselines and LightGBM comparisons on grouped RISS partitions.
`lightgbm_mi400.py` runs the MI-400 LightGBM extension using the captured partitions and feature rankings.
`corrected_representation.py` runs the corrected MLRan representation diagnostics, benign-only BCE VAE, withheld-family experiments, and complete-five-fold amendment.
`run_mlran.py` supplies the original MLRan evaluation and functions imported by `corrected_representation.py`. Its standalone results are reference controls.
`sandbox_path_sensitivity.py` removes the specified sandbox-path predictors and refills the training-only feature budget.
`benchmark_branches.py` measures the original four-branch, single-machine inference workload using locally fitted models.
Keep these scripts at the repository root: they import one another and resolve evidence paths relative to their locations. `data/mlran/load_mlran.py` is the supporting dataset loader; its standalone CLI defaults to RFE, so specify `--representation MI` if using it directly. Executed-source snapshots inside result folders preserve the code used for the captured runs.
`generate_manuscript_results.py` is retained unchanged because the LightGBM runner hashes it as a protected dependency. It is a legacy generator and must not be used to regenerate the final manuscript. Use only the three current generators listed below.


