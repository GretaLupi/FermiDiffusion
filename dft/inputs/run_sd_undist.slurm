#!/bin/bash
#SBATCH --job-name=tase2-undist
#SBATCH --partition=batch-csl,batch-skl,batch-hsw
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --output=/scratch/work/moustaa1/tase2/logs/undist-%j.out
#SBATCH --error=/scratch/work/moustaa1/tase2/logs/undist-%j.err

# THE CONTROL, done properly this time.
#
# The first attempt (sd_ideal) was built from the ATOMIC_POSITIONS in
# sd_relax.in -- but that file holds the SEEDED geometry, already displaced by
# 0.10/0.20 A. So it just recomputed the relaxation's own starting point and
# reported the seed->relaxed energy drop as if it were the condensation energy.
#
# This runs the genuinely undistorted 1T cell (all 13 Ta on the ideal triangular
# lattice, 6 neighbours at exactly 3.5099 A) at settings matching sd_scf2, so
# the two total energies are directly comparable. It is a 'relax' rather than an
# 'scf' because the ideal 1T Se height should be optimised too -- otherwise the
# comparison unfairly penalises the undistorted structure. Symmetry keeps the Ta
# lattice uniform, so only the Se z coordinate moves.
set -u
module load triton/2024.1-gcc
module load openmpi/4.1.6
module load quantum-espresso/7.2

BASE=/scratch/work/moustaa1/tase2
WORK=$BASE/run/undist
mkdir -p "$WORK"
cd "$WORK" || exit 1
cp "$BASE/inputs/sd_undist.in" .

echo "############ undistorted 1T reference ############"
date
srun pw.x -nk 4 -in sd_undist.in > sd_undist.out 2>&1
echo "exit=$?  $(date)"

echo
grep -c 'number of bfgs steps' sd_undist.out | xargs echo "bfgs steps:"
grep '^!    total energy' sd_undist.out | head -1
grep '^!    total energy' sd_undist.out | tail -1
grep 'the Fermi energy is' sd_undist.out | tail -1
grep -m1 'Final energy' sd_undist.out || echo "(not converged)"

echo
echo "############ CDW CONDENSATION ENERGY ############"
EU=$(grep '^!    total energy' sd_undist.out | tail -1 | awk '{print $5}')
ES=$(grep '^!    total energy' "$BASE/run/sd_relax/sd_scf2.out" 2>/dev/null | tail -1 | awk '{print $5}')
if [ -n "$EU" ] && [ -n "$ES" ]; then
    awk -v u="$EU" -v s="$ES" 'BEGIN{
        d=(s-u)*13605.7;
        printf "  undistorted 1T (relaxed) : %.8f Ry\n", u;
        printf "  Star of David            : %.8f Ry\n", s;
        printf "  condensation energy      : %+.1f meV/cell  (%+.2f meV/atom, %+.1f meV per Ta)\n", d, d/39, d/13;
        if (d < -1) print "  -> CDW IS STABLE in PBE.";
        else print "  -> CDW NOT stabilised; revisit.";
    }'
else
    echo "  waiting on sd_scf2.out from the wannier job (EU=$EU ES=$ES)"
fi
echo "DONE $(date)"
