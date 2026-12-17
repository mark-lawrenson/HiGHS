#!/usr/bin/env bash
# Build and install HiGHS in the layout of the C++ `cmake --install`, from the Rust port.
#
#   tools/install.sh [--prefix DIR] [--int64] [--python]
#
#   DIR/bin/highs                      the command-line solver (target/release/highs-rs)
#   DIR/lib/libhighs.so.1.16.1         the C API (compat/), soname libhighs.so.1, with
#   DIR/lib/libhighs.so{,.1}           the usual links
#   DIR/include/highs/...              the C API headers; HConfig.h says the HighsInt width
#   DIR/lib/pkgconfig/highs.pc         as the C++ install writes it
#   DIR/lib/cmake/highs/               find_package(highs) with the imported target highs::highs
#   DIR/share/doc/HIGHS/               licence and documentation
#
# --int64 builds with 64-bit HighsInt, as the C++ HIGHSINT64 option does. --python also
# builds the highspy wheel into DIR/share/highspy (install it with pip). Linux only: the
# C++ install's macOS and Windows library naming is not reproduced here.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
prefix=/usr/local int64=0 python=0
while [ $# -gt 0 ]; do
    case $1 in
        --prefix) prefix=$2; shift ;;
        --prefix=*) prefix=${1#--prefix=} ;;
        --int64) int64=1 ;;
        --python) python=1 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
[ "$(uname -s)" = Linux ] || { echo "tools/install.sh supports Linux only" >&2; exit 2; }
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/highs/Cargo.toml" | head -1)
major=${version%%.*}
features=() compat_features=() suffix=32
if [ $int64 = 1 ]; then
    features=(--features highs/highsint64) compat_features=(--features highsint64) suffix=64
fi

# Separate target directories, so a 64-bit build never mixes with a 32-bit one.
target=$root/target/install-$suffix
cargo build --release --locked --manifest-path "$root/Cargo.toml" -p highs-rs \
    --target-dir "$target" "${features[@]}"
cargo rustc --release --locked --lib --manifest-path "$root/compat/Cargo.toml" \
    --target-dir "$root/compat/target/install-$suffix" "${compat_features[@]}" \
    -- -C "link-arg=-Wl,-soname,libhighs.so.$major"

lib=$prefix/lib inc=$prefix/include/highs
mkdir -p "$prefix/bin" "$lib/pkgconfig" "$lib/cmake/highs" "$inc" "$prefix/share/doc/HIGHS"
install -m 755 "$target/release/highs-rs" "$prefix/bin/highs"
install -m 755 "$root/compat/target/install-$suffix/release/libhighs.so" "$lib/libhighs.so.$version"
ln -sfn "libhighs.so.$version" "$lib/libhighs.so.$major"
ln -sfn "libhighs.so.$major" "$lib/libhighs.so"
(cd "$root/compat/include" && find . -name '*.h' ! -name HConfig.h -exec install -D -m 644 {} "$inc/{}" \;)
{
    echo '#ifndef HIGHS_RUST_COMPAT_CONFIG_H'
    echo '#define HIGHS_RUST_COMPAT_CONFIG_H'
    [ $int64 = 1 ] && echo '#define HIGHSINT64'
    echo '#endif'
} > "$inc/HConfig.h"

cat > "$lib/pkgconfig/highs.pc" <<EOF
prefix=$prefix
libdir=\${prefix}/lib
includedir=\${prefix}/include/highs

Name: HiGHS
Description: Linear Optimization Software
URL: https://github.com/ERGO-Code/HiGHS
Version: $version
Libs: -L\${libdir} -lhighs
Libs.private:
Cflags: -I\${includedir}
Requires:
Requires.private:
EOF

cat > "$lib/cmake/highs/highs-config.cmake" <<EOF
## HiGHS CMake configuration file (Rust port: the C API)
set(HIGHS_VERSION $version)
get_filename_component(_highs_prefix "\${CMAKE_CURRENT_LIST_DIR}/../../../" ABSOLUTE)
if(NOT TARGET highs::highs)
  add_library(highs::highs SHARED IMPORTED)
  set_target_properties(highs::highs PROPERTIES
    IMPORTED_LOCATION "\${_highs_prefix}/lib/libhighs.so.$version"
    IMPORTED_SONAME "libhighs.so.$major"
    INTERFACE_INCLUDE_DIRECTORIES "\${_highs_prefix}/include;\${_highs_prefix}/include/highs")
endif()
set(HIGHS_INCLUDE_DIRS "\${_highs_prefix}/include/highs")
set(HIGHS_LIBRARIES highs::highs)
unset(_highs_prefix)
EOF
cat > "$lib/cmake/highs/highs-config-version.cmake" <<EOF
set(PACKAGE_VERSION "$version")
if(PACKAGE_FIND_VERSION VERSION_GREATER PACKAGE_VERSION)
  set(PACKAGE_VERSION_COMPATIBLE FALSE)
else()
  if(PACKAGE_FIND_VERSION_MAJOR STREQUAL "$major")
    set(PACKAGE_VERSION_COMPATIBLE TRUE)
  else()
    set(PACKAGE_VERSION_COMPATIBLE FALSE)
  endif()
  if(PACKAGE_FIND_VERSION STREQUAL PACKAGE_VERSION)
    set(PACKAGE_VERSION_EXACT TRUE)
  endif()
endif()
EOF

for f in AUTHORS CITATION.cff CODE_OF_CONDUCT.md CONTRIBUTING.md LICENSE.txt README.md THIRD_PARTY_NOTICES.md PORTING.md; do
    [ -f "$root/$f" ] && install -m 644 "$root/$f" "$prefix/share/doc/HIGHS/$f"
done

if [ $python = 1 ]; then
    [ $int64 = 1 ] && { echo "highspy is built with 32-bit HighsInt, as the C++ wheels are" >&2; exit 2; }
    command -v maturin >/dev/null || { echo "--python needs maturin (pip install maturin)" >&2; exit 2; }
    maturin build --release --locked -m "$root/highspy/Cargo.toml" -o "$prefix/share/highspy"
fi
echo "installed HiGHS $version ($suffix-bit HighsInt) in $prefix"
