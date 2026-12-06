# shellcheck shell=bash
# Host NVIDIA driver for Nix's vulkan-loader on a non-NixOS host.
#
# Sourced by the default dev shell's hook (needs SVS_RUNTIME_LD_PATH and SVS_LAVAPIPE_ICD).
# Nix's vulkan-loader cannot see Arch's ICD, and the host's libraries must not be put on
# the library path wholesale (host libc would then mix with Nix's). So, for the RUNNING
# driver version:
#   1. read the version from /sys/module/nvidia/version;
#   2. make ${XDG_CACHE_HOME:-~/.cache}/sim-vis-3d/hostgl-<version>-v2/ with symlinks to only
#      libGLX_nvidia.so.0, libEGL_nvidia.so.0, libnvidia-*.so.<version>, libnvidia-api.so.1 and
#      libnvidia-allocator.so.1 (the driver dlopens the last by soname); the -v2 suffix makes
#      caches built before that link existed be rebuilt;
#   3. write nvidia_icd.json there (absolute library_path, API version from the host's ICD);
#   4. export VK_DRIVER_FILES to it and __EGL_VENDOR_LIBRARY_FILENAMES to NVIDIA's EGL vendor
#      file (without it NVIDIA's ICD returns no vkCreateInstance), and append the directory
#      to SVS_RUNTIME_LD_PATH (used by nix/with-runtime only);
#   5. with no NVIDIA module loaded (or its user-space libraries missing), fall back to
#      lavapipe and say so.
#
# Run directly (`bash nix/hostgl.sh`) it only prints what it would export.

svs_hostgl() {
  local libdir=/usr/lib
  local host_icd=/usr/share/vulkan/icd.d/nvidia_icd.json
  local egl_vendor=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
  local version dir tmp api lib

  if [ ! -r /sys/module/nvidia/version ]; then
    svs_hostgl_fallback "no NVIDIA kernel module loaded"
    return 0
  fi
  version=$(cat /sys/module/nvidia/version)
  if [ ! -e "$libdir/libGLX_nvidia.so.0" ] || [ ! -e "$libdir/libnvidia-glcore.so.$version" ]; then
    svs_hostgl_fallback "NVIDIA module $version loaded but its user-space libraries are not in $libdir (driver updated without a reboot?)"
    return 0
  fi

  dir="${XDG_CACHE_HOME:-$HOME/.cache}/sim-vis-3d/hostgl-$version-v2"
  if [ ! -f "$dir/nvidia_icd.json" ]; then
    mkdir -p "$(dirname "$dir")"
    tmp=$(mktemp -d "$dir.tmp.XXXXXX") || return 1
    for lib in "$libdir/libGLX_nvidia.so.0" "$libdir/libEGL_nvidia.so.0" \
      "$libdir"/libnvidia-*.so."$version" "$libdir/libnvidia-api.so.1" "$libdir/libnvidia-allocator.so.1"; do
      [ -e "$lib" ] && ln -s "$lib" "$tmp/$(basename "$lib")"
    done
    api=$(sed -n 's/.*"api_version"[[:space:]]*:[[:space:]]*"\([0-9.]*\)".*/\1/p' "$host_icd" 2>/dev/null | head -n 1)
    [ -n "$api" ] || api=1.4.0
    printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"%s"}}\n' \
      "$libdir/libGLX_nvidia.so.0" "$api" >"$tmp/nvidia_icd.json"
    # Atomic publish; another shell may have won the race, which is fine.
    mv -T "$tmp" "$dir" 2>/dev/null || rm -rf "$tmp"
  fi

  export VK_DRIVER_FILES="$dir/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="$egl_vendor"
  export SVS_HOSTGL_DIR="$dir"
  export SVS_RUNTIME_LD_PATH="${SVS_RUNTIME_LD_PATH:+$SVS_RUNTIME_LD_PATH:}$dir"
  echo "svs default shell: Vulkan via host NVIDIA $version ($dir)" >&2
}

svs_hostgl_fallback() {
  echo "svs default shell: $1; falling back to Mesa lavapipe" >&2
  export VK_DRIVER_FILES="${SVS_LAVAPIPE_ICD:?SVS_LAVAPIPE_ICD unset: source this from the dev shell}"
  unset __EGL_VENDOR_LIBRARY_FILENAMES SVS_HOSTGL_DIR
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -eu
  : "${SVS_LAVAPIPE_ICD:=unset}"
  SVS_RUNTIME_LD_PATH=${SVS_RUNTIME_LD_PATH:-}
  svs_hostgl
  echo "VK_DRIVER_FILES=$VK_DRIVER_FILES"
  echo "__EGL_VENDOR_LIBRARY_FILENAMES=${__EGL_VENDOR_LIBRARY_FILENAMES:-}"
  echo "SVS_RUNTIME_LD_PATH=$SVS_RUNTIME_LD_PATH"
else
  svs_hostgl
  unset -f svs_hostgl svs_hostgl_fallback
fi
