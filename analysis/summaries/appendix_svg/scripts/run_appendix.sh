#!/usr/bin/env bash
# Appendix robustness fits on the SVG displays: colour reliability .75 and no condition-specific terms.
# Endpoint benchmark and kappa-hierarchy use the existing primary fits and need no refit.
set -uo pipefail
R=/home/csp/Documents/00_HW/svg_displays_20261127
PY=/home/csp/Documents/00_HW/numpyro_adjective_modelling_model_contrast_audit/.venv/bin/python
ENC=$R/data/production_model_input_svg_encoded.npz
SHA=$(sha256sum $ENC | cut -d' ' -f1)
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
cd $R
fit() { # out flag model
  local out=$1 flag=$2 model=$3
  # The CUDA plugin segfaults intermittently while the GPU is shared with other jobs, so retry.
  for attempt in 1 2 3; do
    [ -f $out/primary/$model.nc ] && break
    rm -f $out/primary/${model}_manifest.json $out/primary/${model}_sampling_checkpoint.npz  # left by a crashed attempt
    JAX_PLATFORMS=cuda $PY models/production/run_corrected_primary.py --model $model \
      --output $out/primary $flag --input $ENC --input-sha256 $SHA --warmup 1000 --samples 1000 --max-tree-depth 6 2>&1 | grep -v -i warn | tail -2
  done
  [ -f $out/primary/$model.nc ] && echo "FIT_DONE $out $model" || echo "FIT_FAILED $out $model"
}
diag() { # out model
  [ -f $1/primary/$2.nc ] || return
  [ -f $1/summaries/corrected_inputs/$2_pointwise_loo.csv ] || JAX_PLATFORMS=cpu $PY models/production/diagnose_corrected_primary.py \
    $1/primary/$2.nc --encoded $ENC --output $1/summaries/corrected_inputs 2>&1 | grep -v -i warn | tail -1
  echo "DIAG_DONE $1 $2"
}
for m in K-HO K-UPD-HO; do fit $R/nu075 "--colour-reliability 0.75" $m; diag $R/nu075 $m; done
for m in G-HO I-HO K-HO G-UPD-HO I-UPD-HO K-UPD-HO; do fit $R/no_cond --drop-condition-terms $m; diag $R/no_cond $m; done
for m in G-HO I-HO K-HO K-HKO G-UPD-HO I-UPD-HO K-UPD-HO K-UPD-HKO; do diag $R/fits $m; done
echo APPENDIX_DONE
