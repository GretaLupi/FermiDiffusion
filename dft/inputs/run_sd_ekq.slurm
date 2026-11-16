#!/bin/bash
#SBATCH --job-name=tase2-ekq
#SBATCH --partition=batch-csl,batch-skl,batch-hsw
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --time=04:00:00
#SBATCH --mem=96G
#SBATCH --output=/scratch/work/moustaa1/tase2/logs/ekq-%j.out
#SBATCH --error=/scratch/work/moustaa1/tase2/logs/ekq-%j.err

# Converged hoppings for the Star-of-David band WITHOUT wannier90.
#
# For a single isolated band H(k) = E(k) is gauge-invariant, so t(R) is just the
# Fourier transform of the DFT band on a uniform mesh. Wannier90 was only ever a
# middleman here, and it is the middleman that forces storing wavefunctions for
# every k-point. Two failures came from exactly that:
#
#   19717921  exit 143, wrote wfc onto a 100%-full filesystem
#   19723870  OUT_OF_MEMORY, disk_io='low' held 56 GB of wfc in a 48 GB job
#
# calculation='bands' + disk_io='nowf' computes eigenvalues and writes NO
# wavefunctions, so a dense mesh costs neither disk nor memory.
#
# WHY A DENSER MESH AT ALL. 6x6 and 8x8 agree on the on-site energy and t1 to
# ~1%, but differ by 13-15% on t2 and t3, and t5 at 38 A is still 0.43 meV --
# the band has genuinely long-range hopping, so coarse meshes alias the far
# shells into the near ones. It is the t3/t1 ratio that makes this band
# non-triangular and sets the contour shapes.
set -u
module load triton/2024.1-gcc
module load openmpi/4.1.6
module load quantum-espresso/7.2

export ECUTWFC=${ECUTWFC:-50}
export ECUTRHO=${ECUTRHO:-400}
export DEGAUSS=${DEGAUSS:-0.001}
export NKSCF=${NKSCF:-12}
export NSCFK=${NSCFK:-12}       # uniform mesh for the Fourier transform
NPOOL=${NPOOL:-4}

BASE=/scratch/work/moustaa1/tase2
export PSEUDO=$BASE/pseudo
export WORK=$BASE/run/sd_relax
cd "$WORK" || exit 1

echo "############ pre-flight ############"
df -h /scratch/work/moustaa1 | tail -1
rm -rf out/sd.wfc* 2>/dev/null
for f in out/sd.save/charge-density.dat out/sd.save/data-file-schema.xml; do
    [ -f "$f" ] || { echo "*** $f missing -- rerun the scf ***"; exit 1; }
done
echo "  restart files present"

echo
echo "############ inputs ############"
python3 "$BASE/analysis/make_sd_wann_inputs.py" || exit 1
grep -E "disk_io|nosym|nbnd|calculation" sd_ekq.in
echo "  k-points: $(sed -n '/K_POINTS crystal/,$p' sd_ekq.in | grep -c '^  ')"

echo
echo "############ eigenvalues on the uniform mesh ############"
date
srun pw.x -nk $NPOOL -in sd_ekq.in > sd_ekq.out 2>&1
rc=$?
echo "exit=$rc  $(date)"
grep -m1 'number of k points=' sd_ekq.out
echo "  k-blocks written: $(grep -c 'bands (ev)' sd_ekq.out)"
if [ $rc -ne 0 ]; then
    echo "FAILED"; grep -iE '%%%%|Error in routine|Out Of Memory' sd_ekq.out | head -5
    exit 1
fi

echo
echo "############ disk / memory footprint ############"
du -sh "$WORK" 2>/dev/null
du -sh "$WORK/out" 2>/dev/null
echo "DONE $(date)"
