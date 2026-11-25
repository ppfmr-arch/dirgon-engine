# nix-shell: runtime and build deps for Dirgon Engine (Vulkan, Wayland/X11, ALSA).
{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell {
  packages = with pkgs; [ pkg-config alsa-lib ];
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (with pkgs; [
    vulkan-loader wayland libxkbcommon alsa-lib xorg.libX11 xorg.libXcursor xorg.libXi xorg.libXrandr
  ]);
}
