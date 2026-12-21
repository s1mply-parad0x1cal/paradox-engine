#!/usr/bin/env bash
# Called in the Jammy UI container with the rustup toolchain and vendored sources mounted read-only.
set -euo pipefail
export PATH="/opt/rust/bin:$PATH"
export CARGO_HOME=/work/cargo CARGO_TARGET_DIR=/work/ui HOME=/work/home
mkdir -p "$CARGO_HOME" "$HOME"
cat > "$CARGO_HOME/config.toml" <<'CARGO'
[source.crates-io]
replace-with = "vendored-sources"
[source.vendored-sources]
directory = "/vendor"
CARGO
rustc --version
export RUSTFLAGS='-D warnings -L native=/opt/ui-libm'
cargo build --frozen --release --manifest-path ui/Cargo.toml --jobs "$RELEASE_JOBS"
"$CARGO_TARGET_DIR/release/paradox-ui" --version
python3 tools/check_elf_portability.py --max-glibc 2.34 --max-glibcxx 3.4.30 "$CARGO_TARGET_DIR/release/paradox-ui"
