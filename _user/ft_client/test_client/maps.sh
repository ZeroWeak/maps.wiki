#!/usr/bin/env bash

# Check the compiled module
file add_module.vmfb  # Should show "IREE VM FlatBuffer"

# Look for the dialect declaration
head -n 50 add_model.mlir

#iree-compile \
#  --iree-input-type=stablehlo \
#  --iree-hal-target-backends=llvm-cpu \
#  --iree-llvmcpu-target-cpu-features=host \
#  --iree-global-optimization-opt-level=0 \
#  --mlir-print-ir-after-all \
#  --mlir-print-ir-after-failure \
#  add_model_stablehlo.mlir \
#  -o add_module.vmfb
  
# Test execution
iree-run-module \
  --module=add_module.vmfb \
  --function=serving_default \
  --input="1x2xf32=[1.0,2.0]" \
  --input="1x2xf32=[3.0,4.0]"

cat $ARTIFACT
curl -s -X POST \
  -H "Authorization: Bearer ${BEARER}" \
  -H "Content-Type: application/json" \
  https://us-central1-feedmapping.cloudfunctions.net/function \
  --data @${ARTIFACT} | jq '.'
