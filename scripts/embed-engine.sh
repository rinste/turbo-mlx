#!/bin/zsh
# Run by the app's "Embed turbo-engine" build phase: builds the engine (scripts/build-engine.sh)
# and puts it in the app bundle, signed like the app, with the agents' MCP helper beside it. The
# binary goes to Contents/MacOS, where the app looks for an auxiliary executable, and its resource
# bundles (mlx-swift's Metal library) to Contents/Resources, where MLX finds them from inside an
# app. The engine is signed with Engine/turbo-engine.entitlements, which make it inherit the app's
# sandbox: a sandboxed app can only start a helper that does.
#
# `turbo`, the command-line tool, goes beside it in the GitHub build: signed without the sandbox,
# as a command-line tool is, so that a terminal (or a coding agent) can run it; it reaches the
# Metal library in Contents/Resources the same way. The sealed build leaves it out: every
# executable of that one is sandboxed.
#
# The app cannot generate images without it, so a failure here fails the build. The engine is
# rebuilt only when Engine/ (its dependencies included) or build-engine.sh changed since the copy
# in the bundle; the first build takes a few minutes (MLX's C++ core and Metal kernels), the next
# ones seconds.
set -uo pipefail

cd "$SRCROOT"
BIN_DIR="$TARGET_BUILD_DIR/$EXECUTABLE_FOLDER_PATH"
RES_DIR="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH"
ENGINE="$BIN_DIR/turbo-engine"
CLI="$BIN_DIR/turbo"
ENTITLEMENTS="$SRCROOT/Engine/turbo-engine.entitlements"
WITH_CLI=1
[[ "${TURBO_MLX_CHANNEL:-}" == sealed ]] && WITH_CLI=0

# turbo-mlx-mcp, which agents start to reach the app's MCP server (TurboMLX/Agents): one Swift file,
# built here and signed like the engine but with no entitlements, so that it runs with the agent's
# own permissions (it reads the pictures an agent names and copies results where it asks). Not in
# the sealed build, which has no server.
HELPER="$BIN_DIR/turbo-mlx-mcp"
HELPER_SOURCE="Helpers/turbo-mlx-mcp/main.swift"
if [[ "${TURBO_MLX_CHANNEL:-}" != sealed ]]; then
  if [[ ! -x "$HELPER" || "$HELPER_SOURCE" -nt "$HELPER" || scripts/embed-engine.sh -nt "$HELPER" ]]; then
    mkdir -p "$BIN_DIR"
    xcrun --sdk macosx swiftc -swift-version 5 -O -target "arm64-apple-macos${MACOSX_DEPLOYMENT_TARGET:-15.0}" \
        -o "$HELPER" "$HELPER_SOURCE" || {
      print "error: turbo-mlx-mcp did not build"
      rm -f "$HELPER"
      exit 1
    }
  fi
  if [[ "${CODE_SIGNING_ALLOWED:-NO}" == YES && -n "${EXPANDED_CODE_SIGN_IDENTITY:-}" ]]; then
    helper_flags=(--force --sign "$EXPANDED_CODE_SIGN_IDENTITY" --identifier "$PRODUCT_BUNDLE_IDENTIFIER.mcp")
    [[ "${ENABLE_HARDENED_RUNTIME:-NO}" == YES ]] && helper_flags+=(--options runtime)
    [[ -n "${OTHER_CODE_SIGN_FLAGS:-}" ]] && helper_flags+=(${=OTHER_CODE_SIGN_FLAGS})
    codesign "${helper_flags[@]}" "$HELPER" || {
      print "error: could not sign turbo-mlx-mcp"
      rm -f "$HELPER"
      exit 1
    }
  fi
  print "Embedded turbo-mlx-mcp in $WRAPPER_NAME"
fi

# Its sources, the resolved dependencies (a new mlx-swift must not ship an old engine) and how it
# is built.
if [[ -x "$ENGINE" && ( $WITH_CLI == 0 || -x "$CLI" ) && -z "$(find Engine/Package.swift Engine/Package.resolved \
      Engine/Sources TurboMLX/Models TurboMLX/Services "$ENTITLEMENTS" scripts/build-engine.sh -newer "$ENGINE" | head -1)" ]]; then
  print "turbo-engine is up to date in $WRAPPER_NAME"
  exit 0
fi

# The engine's own xcodebuild must not inherit this build's settings (SDKROOT, ARCHS,
# TOOLCHAINS…), which a build phase gets in its environment; it keeps only what finds Xcode.
if ! env -i HOME="$HOME" USER="${USER:-}" PATH="/usr/bin:/bin:/usr/sbin:/sbin" \
      ${DEVELOPER_DIR:+DEVELOPER_DIR="$DEVELOPER_DIR"} TURBO_MLX_SKIP_CLI=$(( 1 - WITH_CLI )) \
      /bin/zsh scripts/build-engine.sh "$BIN_DIR" "$RES_DIR"; then
  print "error: turbo-engine did not build; its xcodebuild output is above"
  rm -f "$ENGINE" "$CLI"
  exit 1
fi

# Signed with the app's identity and options: ad hoc ("-") in a local build, Developer ID with
# the hardened runtime and a timestamp in a release, so notarization accepts the nested binary.
if [[ "${CODE_SIGNING_ALLOWED:-NO}" == YES && -n "${EXPANDED_CODE_SIGN_IDENTITY:-}" ]]; then
  flags=(--force --sign "$EXPANDED_CODE_SIGN_IDENTITY")
  [[ "${ENABLE_HARDENED_RUNTIME:-NO}" == YES ]] && flags+=(--options runtime)
  # In the sealed build (TURBO_MLX_CHANNEL in the "TurboMLX Sealed" target) the engine gets an
  # identifier under the app's, as Apple wants for a helper tool in a sealed app; the GitHub
  # build keeps the file name, as it always had.
  engine_id=()
  [[ "${TURBO_MLX_CHANNEL:-}" == sealed ]] && engine_id=(--identifier "$PRODUCT_BUNDLE_IDENTIFIER.turbo-engine")
  [[ -n "${OTHER_CODE_SIGN_FLAGS:-}" ]] && flags+=(${=OTHER_CODE_SIGN_FLAGS})
  tools=("$ENGINE")
  [[ $WITH_CLI == 1 ]] && tools+=("$CLI")
  for item in "$RES_DIR"/*.bundle(N) "${tools[@]}"; do
    extra=()
    [[ "$item" == "$ENGINE" ]] && extra=(--entitlements "$ENTITLEMENTS" "${engine_id[@]}")
    # No entitlements at all: a tool with the sandbox's `inherit` dies when a shell starts it.
    [[ "$item" == "$CLI" ]] && extra=(--identifier "$PRODUCT_BUNDLE_IDENTIFIER.turbo")
    codesign "${flags[@]}" "${extra[@]}" "$item" || {
      print "error: could not sign ${item:t}"
      rm -f "$ENGINE" "$CLI"
      exit 1
    }
  done
fi
print "Embedded turbo-engine$( [[ $WITH_CLI == 1 ]] && print " and turbo") in $WRAPPER_NAME"
