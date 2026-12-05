#!/bin/bash -e
#SBATCH --job-name=simvis3d_allgrids_build_smoke
#SBATCH --account=rch-quakecore
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH --output=/scratch/jobs/jfa92/sim_vis_3d/allgrids/logs/%x-%j.out
# (1) build ucgmsim/sw4 branch ssioutput-all-grids (e8da5b05) with the production build's
#     CMake options and the same spack dependency prefixes (read-only), GCCcore 14.3.0 and
#     OpenMPI 5.0.8 (the production spack build of sw4@git.5b31a786 /vgue2hq);
# (2) a 4 s smoke run of the parent grid stack with both ssioutput commands.
source /scratch/jobs/jfa92/sim_vis_3d/allgrids/env.sh
SP=/scratch/projects/rch-quakecore/realtime/builds/sw4/spack-prefix/spack/opt/spack/linux-x86_64_v4
HDF5=$SP/hdf5-1.14.6-rq5j47r4yn6oc3f6fdeyd5gw7sb72tm4
PROJ=$SP/proj-9.7.0-sy6pbwpalqpq3qkth7pr2lkcreqzsnav
FFTW=$SP/fftw-3.3.10-mq7ujtey62eww4teihpl5jdp7rj2vzbj
ZFP=$SP/zfp-1.0.1-wp6g6eftazqalz77r67ub23wcldjj6am
H5ZZFP=$SP/h5z-zfp-1.1.1-nzyrlrwclpmij4bdddbrxuv5lc3hnkdk
DEPS="$FFTW;$H5ZZFP;$SP/openblas-0.3.30-rai6sv7udwvwvwhu5lswzmqsuorr4hts;$PROJ;$HDF5;$ZFP;$SP/curl-8.15.0-mcte5s5ihgzxlbpmp2pzx2p4t3qvmpgm;$SP/libtiff-4.7.0-xxiu47gjld6zdeacmvx4gyyktmjlbcoy;$SP/sqlite-3.50.4-g7a3ujygv6wd6cbpzarnew3yzlapujcb;$SP/nghttp2-1.67.1-tjusvn577f2aihli2anmkchxpauanhef;$SP/openssl-3.6.0-mpdvwm4rnno4odkspioliictbggqyw22;$SP/libjpeg-turbo-3.0.4-5dvubhnsldqdjiifdppux2ctojvmh63n;$SP/zlib-ng-2.2.4-pbii2j2gaqtk7ahmfhqwg7phplcontzm"
OMPI=/shared/prefix2025/easybuild/software/rockylinux/9.5/amd/zen3/software/OpenMPI/5.0.8-GCC-14.3.0
GCCC=/shared/prefix2025/easybuild/software/rockylinux/9.5/amd/zen3/software/GCCcore/14.3.0
B=/scratch/jobs/jfa92/sim_vis_3d/sw4-allgrids
# Spack's compiler wrapper adds -rpath for every dependency; without it libproj's own
# dependencies (libtiff, curl, sqlite) do not resolve at link time (job 595522). The
# toolchain's ld (Gentoo prefix, sysroot /shared/prefix2025) does not search -rpath dirs for
# indirect dependencies (job 595523), so -rpath-link is needed as well (checked on a 3-line
# libproj test program on the login node).
RP=""
for p in ${DEPS//;/ } $SP/gcc-runtime-14.3.0-z3yk6ghkkxphu5xkn4jrqhioft7x4hsm; do
    for l in $p/lib $p/lib64; do [[ -d $l ]] && RP="$RP -Wl,-rpath,$l -Wl,-rpath-link,$l"; done
done
date; git -C $B/src rev-parse HEAD
mkdir -p $B/build && cd $B/build
/shared/prefix2025/usr/bin/cmake -G 'Unix Makefiles' $B/src \
  -DCMAKE_C_COMPILER=$GCCC/bin/gcc -DCMAKE_CXX_COMPILER=$GCCC/bin/g++ -DCMAKE_Fortran_COMPILER=$GCCC/bin/gfortran \
  -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_VERBOSE_MAKEFILE:BOOL=ON -DCMAKE_INTERPROCEDURAL_OPTIMIZATION:BOOL=OFF \
  -DCMAKE_POLICY_DEFAULT_CMP0090:STRING=NEW -DCMAKE_FIND_USE_PACKAGE_REGISTRY:BOOL=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS:BOOL=ON \
  "-DCMAKE_PREFIX_PATH:STRING=$DEPS" "-DCMAKE_EXE_LINKER_FLAGS:STRING=$RP" \
  -DUSE_PROJ:BOOL=ON -DUSE_HDF5:BOOL=ON -DUSE_ZFP:BOOL=ON -DUSE_FFTW3:BOOL=ON -DUSE_SZ:BOOL=OFF -DUSE_DOUBLE:BOOL=OFF \
  -DSW4_ARCH_FLAGS:STRING= -DSW4_TARGET:STRING=hpc3-genoa -DSW4_STRICT_FP:BOOL=OFF -DSW4_LTO:BOOL=OFF \
  -DSW4_EXTRA_RELEASE_FLAGS:STRING=-mprefer-vector-width=256 \
  -DMPI_C_COMPILER:STRING=$OMPI/bin/mpicc -DMPI_CXX_COMPILER:STRING=$OMPI/bin/mpic++ -DMPI_Fortran_COMPILER:STRING=$OMPI/bin/mpif90 \
  -DBLA_VENDOR:STRING=OpenBLAS -DPROJ_ROOT:STRING=$PROJ -DHDF5_ROOT:STRING=$HDF5 -DHDF5_PREFER_PARALLEL:BOOL=ON \
  -DFFTW3_ROOT:STRING=$FFTW -DZFP_ROOT:STRING=$ZFP -DH5Z_ZFP_ROOT:STRING=$H5ZZFP -DBUILD_TESTING:BOOL=OFF \
  &> $B/cmake.log
make -j 96 sw4 &> $B/make.log
date; ls -l $B/build/sw4; ldd $B/build/sw4 > $B/ldd.txt
if grep -q "not found" $B/ldd.txt; then grep "not found" $B/ldd.txt; exit 4; fi
grep -E "march|Werror" $B/make.log | grep -m1 -oE "\-O3 .*-fopenmp" || true
cd "$WORK/smoke"
run_sw4 smoke.in sw4_smoke.log; date
du -sh output_smoke; ls -l output_smoke
