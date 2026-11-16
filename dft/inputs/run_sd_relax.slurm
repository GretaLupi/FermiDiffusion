#!/bin/bash
#SBATCH --job-name=tase2-sd-relax
#SBATCH --partition=batch-csl,batch-skl,batch-hsw
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --output=/scratch/work/moustaa1/tase2/logs/sdrelax-%j.out
#SBATCH --error=/scratch/work/moustaa1/tase2/logs/sdrelax-%j.err

# Phase 1 of the CDW plan: relax the sqrt13 x sqrt13 Star-of-David supercell of
# monolayer 1T-TaSe2 (39 atoms), seeded with the SD lattice distortion.
#
# The seed is essential -- perfect 1T is a stationary point, so an unseeded
# relaxation sits on the saddle and never falls into the star. The 12 outer Ta
# of each cluster start pulled inward (inner ring 0.10 A, outer ring 0.20 A).
#
# Success = Ta-Ta bonds inside the star contract further and the total energy
# drops below the undistorted 1T reference.
set -u
module load triton/2024.1-gcc
module load openmpi/4.1.6
module load quantum-espresso/7.2
module load wannier90/3.1.0

# Cutoffs for the LIGHT pseudos (Ta.pbe-spn z=13, Se.pbe-n z=6): PSLibrary
# suggests 43.4/264.1 Ry, so these carry a comfortable margin. The heavy pair
# (4f + 3d in valence) needed 55/550 and 767 electrons / 461 bands, which ran at
# ~15 min per SCF -- far too slow to finish a BFGS relaxation in the time limit.
ECUTWFC=${ECUTWFC:-50}
ECUTRHO=${ECUTRHO:-400}
NK=${NK:-3}          # SD-cell BZ is 13x smaller: 4x4 here ~ 14x14 primitive
NPOOL=${NPOOL:-3}    # 3 irreducible k-points -> one pool each; scales far better
                     # than spreading 24 ranks over plane waves alone

BASE=/scratch/work/moustaa1/tase2
IN=$BASE/inputs
WORK=$BASE/run/sd_relax
mkdir -p "$WORK"
cd "$WORK" || exit 1

sed -e "s|__ECUTWFC__|$ECUTWFC|g" -e "s|__ECUTRHO__|$ECUTRHO|g" \
    -e "s|__NK__|$NK|g" -e "s|__PSEUDO__|$BASE/pseudo|g" \
    "$IN/sd_relax.in.template" > sd_relax.in
if grep -q '__' sd_relax.in; then
    echo "UNSUBSTITUTED PLACEHOLDER:"; grep '__' sd_relax.in; exit 1
fi

echo "############ SD relaxation: 39 atoms ############"
grep -c '^  Ta\|^  Se' sd_relax.in | xargs echo "atoms in input:"
srun pw.x -nk $NPOOL -in sd_relax.in > sd_relax.out 2>&1

echo
echo "############ outcome ############"
if grep -q 'Final energy' sd_relax.out; then
    echo "RELAXATION CONVERGED"
    grep 'Final energy' sd_relax.out | tail -1
else
    echo "did not reach 'Final energy' -- check nstep / forces"
fi
grep -c 'number of bfgs steps' sd_relax.out | xargs echo "bfgs steps:"
grep '^!    total energy' sd_relax.out | head -1
grep '^!    total energy' sd_relax.out | tail -1
echo
echo "--- final Fermi level ---"
grep 'the Fermi energy is' sd_relax.out | tail -1
echo "--- final coordinates written to sd_relax.out (ATOMIC_POSITIONS blocks) ---"
grep -n 'Begin final coordinates' sd_relax.out | tail -1
echo "DONE"
