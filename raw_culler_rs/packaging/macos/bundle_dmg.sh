#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-aarch64-apple-darwin}"
ARCH_LABEL="${2:-arm64}"
APP_NAME="RAW Culler"
APP_BUNDLE="dist/${APP_NAME}.app"
DMG_PATH="dist/RawCuller-0.2.0-macOS-${ARCH_LABEL}.dmg"

rm -rf "${APP_BUNDLE}" "${DMG_PATH}"
mkdir -p "${APP_BUNDLE}/Contents/MacOS"
mkdir -p "${APP_BUNDLE}/Contents/Frameworks"
mkdir -p "${APP_BUNDLE}/Contents/Resources"

cp "target/${TARGET}/release/raw-culler" "${APP_BUNDLE}/Contents/MacOS/raw-culler"
cp "models_manifest.json" "${APP_BUNDLE}/Contents/Resources/models_manifest.json"

# Bundle dynamically linked LGPLv2.1 LibRaw and MIT ONNX Runtime dylibs into Contents/Frameworks
if [ -d "dist_libs" ]; then
  cp dist_libs/*.dylib "${APP_BUNDLE}/Contents/Frameworks/" || true
  for dylib in "${APP_BUNDLE}/Contents/Frameworks/"*.dylib; do
    [ -f "${dylib}" ] || continue
    base_name="$(basename "${dylib}")"
    install_name_tool -id "@executable_path/../Frameworks/${base_name}" "${dylib}" || true
  done
fi

cat > "${APP_BUNDLE}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>RAW Culler</string>
  <key>CFBundleDisplayName</key>
  <string>RAW Culler</string>
  <key>CFBundleIdentifier</key>
  <string>com.rawculler.desktop</string>
  <key>CFBundleVersion</key>
  <string>0.2.0</string>
  <key>CFBundleShortVersionString</key>
  <string>0.2.0</string>
  <key>CFBundleExecutable</key>
  <string>raw-culler</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
</dict>
</plist>
EOF

# Ad-hoc sign so Gatekeeper local validation passes cleanly on Apple Silicon
codesign --force --deep --sign - "${APP_BUNDLE}" || true

hdiutil create -volname "RAW Culler" -srcfolder "${APP_BUNDLE}" -ov -format UDZO "${DMG_PATH}"
echo "Created ${DMG_PATH}"
