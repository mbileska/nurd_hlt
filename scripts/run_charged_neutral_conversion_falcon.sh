#!/bin/bash
# Run in HTCondor on Falcon, next to the canonical filelist and weight report.
set -eo pipefail
unset PYTHONHOME PYTHONPATH
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=el9_amd64_gcc14
CMSSW_SRC=/afs/hep.wisc.edu/user/mbileska/axo_sample_work/CMSSW_16_1_0_pre4/src
cd "$CMSSW_SRC"
eval "$(scram runtime -sh)"
export PYTHONNOUSERSITE=1
cd DPGAnalysis/L1TNanoAOD/test/axoScoutingNano

python3 convert_charged_neutral_v1.py @production_filelists/all.txt \
  --weights production_reports/background_physics_weights.npz \
  --output-dir /hdfs/store/user/mbileska/anomalyNano/2025/nurd_charged_neutral_v1 \
  --staging-dir "${_CONDOR_SCRATCH_DIR:?Use HTCondor for the full conversion}" \
  --expected-files 2008 --expected-events 2582935 --seed 42 --test-fraction 0.2 \
  --charged-neutral --charged-cap 128
