{
  # sim-vis-3d: development shells for the Rust viewer `svs`.
  #
  #   nix develop                 default: workstation, host NVIDIA driver via nix/hostgl.sh
  #   nix develop '.#lavapipe'    Mesa lavapipe only, plus Xvfb, xdotool and ImageMagick (GUI smoke test)
  #   nix develop '.#ci'          lavapipe without the GUI-only tools
  #
  # The runtime library path (vulkan-loader, wayland, X, libglvnd, libdrm, dbus, hdf5, the
  # hostgl dir; the host NVIDIA driver dlopens libdrm.so.2 and libdbus-1.so.3 by soname)
  # is NOT exported as LD_LIBRARY_PATH: uv's Python runs in the same shell and must not
  # load Nix-glibc libraries. It goes into SVS_RUNTIME_LD_PATH; Rust processes get it
  # through nix/with-runtime (cargo's runner, the `svs` and `vulkaninfo` wrappers).
  description = "sim-vis-3d: SW4 3D viewer (Rust svs + Python prepare)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      lib = pkgs.lib;

      # Libraries a Rust process dlopens or links at run time.
      runtimeLibs = with pkgs; [
        vulkan-loader
        wayland
        libxkbcommon
        libx11
        libxcursor
        libxi
        libxrandr
        libxext
        libxcb
        libglvnd
        libdrm # dlopened by the host NVIDIA driver; without it no surface presents
        dbus.lib # libdbus-1.so.3, optional for the NVIDIA driver
        hdf5
      ];

      lavapipeIcd = "${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.x86_64.json";

      # vulkaninfo through the runtime wrapper, so it sees the same loader path and
      # host ICD as a Rust process (vulkan-tools' own binary is not on PATH).
      vulkaninfo = pkgs.writeShellScriptBin "vulkaninfo" ''
        exec "$SVS_ROOT/nix/with-runtime" ${pkgs.vulkan-tools}/bin/vulkaninfo "$@"
      '';

      buildTools = with pkgs; [
        rustc
        cargo
        clippy
        rustfmt
        rust-analyzer
        pkg-config
        hdf5
        mesa
        uv
        vulkaninfo
      ];

      mkSvsShell =
        {
          name,
          hostgl,
          extra ? [ ],
        }:
        pkgs.mkShell {
          inherit name;
          packages = buildTools ++ runtimeLibs ++ extra;
          SVS_LAVAPIPE_ICD = lavapipeIcd;
          shellHook = ''
            # Repo root: the nearest ancestor holding this flake (nix develop may run in a subdirectory).
            SVS_ROOT=$PWD
            while [ "$SVS_ROOT" != / ] && [ ! -f "$SVS_ROOT/flake.nix" ]; do SVS_ROOT=$(dirname "$SVS_ROOT"); done
            export SVS_ROOT
            export CARGO_TARGET_DIR="$SVS_ROOT/target"
            # nix/bin (the `svs` wrapper) shadows target/release/svs, which needs the runtime path.
            export PATH="$SVS_ROOT/nix/bin:$SVS_ROOT/target/release:$PATH"
            export SVS_RUNTIME_LD_PATH="${lib.makeLibraryPath runtimeLibs}"
            unset LD_LIBRARY_PATH
            ${
              if hostgl then
                ''
                  . "$SVS_ROOT/nix/hostgl.sh"
                ''
              else
                ''
                  export VK_DRIVER_FILES="${lavapipeIcd}"
                  unset __EGL_VENDOR_LIBRARY_FILENAMES VK_ICD_FILENAMES
                  echo "svs ${name} shell: Vulkan via Mesa lavapipe only" >&2
                ''
            }
          '';
        };
    in
    {
      devShells.${system} = {
        default = mkSvsShell {
          name = "default";
          hostgl = true;
        };
        lavapipe = mkSvsShell {
          name = "lavapipe";
          hostgl = false;
          extra = [
            pkgs.xvfb
            pkgs.xdotool
            pkgs.imagemagick
          ];
        };
        ci = mkSvsShell {
          name = "ci";
          hostgl = false;
        };
      };
    };
}
