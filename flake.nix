{
  description = "Neuronovo Research Club Project Repository Flake";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [ 
          python313
          uv
          basedpyright
          kaggle
        ];

        env = {
          UV_PYTHON = "3.13";          # use the Nix-provided interpreter
          UV_PYTHON_DOWNLOADS = "never"; # don't let uv fetch its own (unpatched) Python
        };

        # Shared libraries that prebuilt wheels (numpy, torch, ...) expect to find.
        # Not needed if you enable nix-ld system-wide (see below).
        shellHook = ''
          export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ]}:$LD_LIBRARY_PATH

          # The `kaggle` package below is a Nix python3.14 app whose PYTHONPATH
          # propagates into this dev shell and shadows the .venv's Python 3.13
          # packages. Jupyter kernels that inherit it fail to start with
          # "No module named 'rpds.rpds'" (the 3.14 .so can't load under 3.13).
          # The .venv is self-contained, so drop the leaked PYTHONPATH here.
          unset PYTHONPATH 2>/dev/null || true
          echo "🏷️🤔🔎🤖Kaggle: Name That LLM Competition Environment Loaded!"
        '';
      };
    };
}
