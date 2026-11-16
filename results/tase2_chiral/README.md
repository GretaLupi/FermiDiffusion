# 1T-TaSe₂, chiral model (`tase2/model.py: MODELS["chiral"]`), d_cond = 64

Dataset: exact T-matrix QPI averaged over 100 impurity configurations, η = 1 meV, eight energies
per Hamiltonian in both CDW enantiomers, for the chiral t(R) of the PBE band (`dft/`) with its
shells perturbed. Training, benchmark and round trip as for the other runs. Inference on the
measured monolayer grid (`grids.GRIDS["1ttase2_monolayer"]`), every 5th 9 mV window
(34 inputs), C6-symmetrized branch. `provenance/` records every stage of the run, including the
patch of the code it ran on top of.
