#!/bin/bash
# Shared by serial calibration and its production launch recipe. These are
# the GPU-native bucket settings used by the earlier SVP167 workflow.
export APPTAINERENV_HD_GPU_NATIVE_BWC=1
export APPTAINERENV_HD_GPU_NATIVE_BWC_P2P=1
export APPTAINERENV_HD_HBM_BWC_MIN_CSD=100
export APPTAINERENV_HD_HBM_BWC_GB=12
export APPTAINERENV_HD_REQUIRE_GPU_NATIVE_BWC=1
