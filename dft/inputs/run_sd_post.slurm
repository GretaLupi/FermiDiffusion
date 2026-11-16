#!/bin/bash
#SBATCH --job-name=tase2-sd-post
#SBATCH --partition=batch-csl,batch-skl,batch-hsw
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --output=/scratch/work/moustaa1/tase2/logs/sdpost-%j.out
#SBATCH --error=/scratch/work/moustaa1/tase2/logs/sdpost-%j.err

# Everything that follows the SD relaxation and needs no human judgement, run as
# one dependent job so the pipeline keeps moving while the laptop is asleep:
#
#   1. sd_ideal  scf on the UNdistorted cell -- the energy control
#   2. sd_scf    scf on the relaxed star
#   3. sd_bands  Gamma-M-K-Gamma of the SD zone
#   4. sd_nscf   uniform grid with nosym/noinv, ready for Wannier90
#
# It deliberately STOPS before wannier90: picking disentanglement windows for
# the narrow band requires looking at the band structure first, and a blind
# guess overnight would just waste the queue slot.
set -u
module load triton/2024.1-gcc
module load openmpi/4.1.6
module load quantum-espresso/7.2
module load wannier90/3.1.0

export ECUTWFC=${ECUTWFC:-50}
export ECUTRHO=${ECUTRHO:-400}
export NK=${NK:-3}
export NSCFK=${NSCFK:-6}
NPOOL=${NPOOL:-3}

BASE=/scratch/work/moustaa1/tase2
export PSEUDO=$BASE/pseudo
export WORK=$BASE/run/sd_relax
cd "$WORK" || exit 1

# Geometry check FIRST: it degrades gracefully when the relaxation fell short,
# so the log always says what happened even on the failure path.
echo "############ star-of-david geometry check ############"
python3 "$BASE/analysis/check_star.py"

echo
echo "############ building post-relaxation inputs ############"
if ! python3 "$BASE/analysis/make_sd_post_inputs.py"; then
    echo
    echo "### relaxation did not finish -- diagnostics for a restart ###"
    echo "bfgs steps completed: $(grep -c 'number of bfgs steps' sd_relax.out)"
    echo "--- force trajectory ---"
    grep 'Total force' sd_relax.out | tail -10
    echo "--- energy trajectory ---"
    grep '^!    total energy' sd_relax.out | tail -5
    echo
    echo "Restart by copying the last ATOMIC_POSITIONS block out of"
    echo "sd_relax.out into sd_relax.in and resubmitting run_sd_relax.slurm."
    exit 1
fi

run_stage () {                       # $1 = input stem
    echo
    echo "############ $1 ############"
    date
    srun pw.x -nk $NPOOL -in "$1.in" > "$1.out" 2>&1
    rc=$?
    if grep -q 'convergence NOT achieved' "$1.out"; then
        echo "WARNING: $1 did not reach scf convergence"
    fi
    grep -m1 '^!    total energy' "$1.out" || true
    grep -m1 'the Fermi energy is' "$1.out" || true
    echo "exit=$rc  $(date)"
    return $rc
}

# Control first: if the star is NOT lower in energy, everything downstream is
# built on sand and we want that in the log before the expensive stages.
run_stage sd_ideal
run_stage sd_scf   || exit 1
run_stage sd_bands || echo "bands stage failed -- scf output still usable"
run_stage sd_nscf  || echo "nscf stage failed -- rerun before wannierising"

echo
echo "############ ENERGY VERDICT ############"
EI=$(grep '^!    total energy' sd_ideal.out | tail -1 | awk '{print $5}')
ES=$(grep '^!    total energy' sd_scf.out   | tail -1 | awk '{print $5}')
if [ -n "$EI" ] && [ -n "$ES" ]; then
    awk -v i="$EI" -v s="$ES" 'BEGIN{
        d=(s-i)*13605.7;                        # Ry -> meV
        printf "  undistorted 1T : %.8f Ry\n", i;
        printf "  relaxed star   : %.8f Ry\n", s;
        printf "  difference     : %+.1f meV per 39-atom cell (%+.2f meV/atom)\n", d, d/39;
        if (d < -1) print "  -> STAR IS LOWER IN ENERGY: the CDW is stable in PBE.";
        else if (d > 1) print "  -> star is HIGHER: PBE does not support this distortion.";
        else print "  -> degenerate within 1 meV: inconclusive.";
    }'
else
    echo "  could not extract both energies"
fi

echo
echo "############ BAND STRUCTURE AT E_F ############"
# 325 electrons is odd, so band 163 is half filled: PBE must be metallic here.
grep 'the Fermi energy is' sd_scf.out | tail -1
echo "(half-filled band = 163; a gap at E_F would mean something is wrong)"
echo
echo "DONE $(date)"
