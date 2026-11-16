#!/bin/bash
#SBATCH --job-name=tase2-sd-wann
#SBATCH --partition=batch-csl,batch-skl,batch-hsw
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --output=/scratch/work/moustaa1/tase2/logs/sdwann-%j.out
#SBATCH --error=/scratch/work/moustaa1/tase2/logs/sdwann-%j.err

# Refined electronic structure + Wannierisation of the Star-of-David band.
#
# The first pass resolved the structure but not the band: degauss was 8.6x the
# 16 meV bandwidth on a 3-k-point mesh. Redo the density properly, then
# Wannierise. Band 163 is isolated (110 meV below, 422 meV above), so this is
# the easy case -- one band, one Wannier function, no disentanglement.
set -u
module load triton/2024.1-gcc
module load openmpi/4.1.6
module load quantum-espresso/7.2
module load wannier90/3.1.0

export ECUTWFC=${ECUTWFC:-50}
export ECUTRHO=${ECUTRHO:-400}
export DEGAUSS=${DEGAUSS:-0.001}     # 13.6 meV, vs 136 meV before
export NKSCF=${NKSCF:-12}            # dense: narrow metallic band at E_F
export NSCFK=${NSCFK:-8}             # 8x8x1 uniform mesh for Wannier90
NPOOL=${NPOOL:-4}

BASE=/scratch/work/moustaa1/tase2
export PSEUDO=$BASE/pseudo
export WORK=$BASE/run/sd_relax
cd "$WORK" || exit 1

echo "############ building refined inputs ############"
python3 "$BASE/analysis/make_sd_wann_inputs.py" || exit 1

stage () {
    echo; echo "############ $1 ############"; date
    srun pw.x -nk $NPOOL -in "$1.in" > "$1.out" 2>&1
    rc=$?
    grep -q 'convergence NOT achieved' "$1.out" && echo "WARNING: $1 not converged"
    grep -m1 '^!    total energy' "$1.out" || true
    grep -m1 'the Fermi energy is' "$1.out" || true
    echo "exit=$rc  $(date)"
    return $rc
}

stage sd_scf2   || exit 1
stage sd_bands2 || echo "bands failed -- continuing, scf is what wannier needs"
stage sd_nscf2  || exit 1

echo
echo "############ wannier90 -pp ############"
date
cp sd.win sd.win.bak
srun -n 1 wannier90.x -pp sd || { echo "wannier90 -pp FAILED"; exit 1; }
grep -E 'Number of Wannier|b-vector|Shell' sd.wout 2>/dev/null | head -20

echo
echo "############ pw2wannier90 ############"
date
srun pw2wannier90.x -in sd.pw2wan.in > sd.pw2wan.out 2>&1
rc=$?; echo "exit=$rc"
tail -5 sd.pw2wan.out
[ $rc -ne 0 ] && exit 1

echo
echo "############ wannier90 ############"
date
srun -n 1 wannier90.x sd
rc=$?; echo "exit=$rc"

echo
echo "############ RESULT ############"
echo "--- final spread ---"
grep -A4 'Final State' sd.wout | tail -5
echo "--- spread decomposition ---"
grep -E 'Omega I|Omega D|Omega OD|Omega Total' sd.wout | tail -6
echo "--- hoppings from sd_hr.dat ---"
if [ -f sd_hr.dat ]; then
    head -3 sd_hr.dat
    echo "(R1 R2 R3  i j  Re(t) Im(t) in eV -- on-site is 0 0 0)"
    awk 'NR>4 && NF==7 {printf "  %3d %3d %3d   %10.6f %10.6f\n",$1,$2,$3,$6,$7}' sd_hr.dat \
      | sort -k4,4gr | head -12
else
    echo "sd_hr.dat NOT written"
fi
echo
echo "DONE $(date)"
