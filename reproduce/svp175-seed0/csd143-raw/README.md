# SVP175 seed 0, CSD142 to CSD143

This is the run7 source and profile for two H200 NVLs and 252 GiB RAM. The build includes an optional AVX-512 VBMI/VBMI2 codec and requires an appropriate host CPU. The launcher disables Pack7 and uses raw host and GPU caches with NVMe overflow. The run was stopped before completion.

Build from the repository root with the H200 CUDA and NTL environment.

    CLEAN=1 JOBS=12 TARGETS=hd_sieve bash tools/build_h200x2.sh

Use a local XFS work directory containing L_175_0.raw, L_175_0.bkz156.pre and a completed run5_142/.pool with sieve142.done inside run5_142. Set WORK to its absolute path. Use an unused destination and at least 480 GiB free for copy-on-write growth.

    mkdir "$WORK/run7_143_raw"
    cp reproduce/svp175-seed0/csd143-raw/* "$WORK/run7_143_raw/"
    ln -s "$PWD" "$WORK/run7_143_raw/build"
    cd "$WORK/run7_143_raw"
    mkdir -p .{bucket,sol,uid}/{0,1}
    bash prepare.sh && bash run.sh >pipeline.log 2>&1

The NFS restore kit provides an alternative using a private extracted checkpoint and a prebuilt executable. Follow its restore.sh instead of prepare.sh for that case. Check sieve143.done and pipeline.log before using any output pool as a checkpoint.
