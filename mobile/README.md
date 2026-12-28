# VAIDH Android companion
The native Capacitor shell is a small browser companion for the deployed VAIDH legal workbench, not a replacement for its web frontend. It opens only https://vaidh-legal-workbench.vercel.app/ using @capacitor/browser (Android browser/Custom Tab; regular browser navigation for Vite web). Browser session and Neon authentication remain in the browser, not in the shell. No private data, user tokens, or credentials are embedded. Network connection is required. The browser itself controls cookie policies and may require sign-in.

## Build
Requires Node 22+, Java 21, Android Studio/SDK 35, and Android command-line tools.
From mobile/:
```sh
npm ci
npm run build
npm install --no-save @capacitor/android@7.6.11
npx cap add android
npx cap sync android
cd android
./gradlew assembleDebug
```
For subsequent builds, skip cap add android and repeat build/sync/assemble. APK output: android/app/build/outputs/apk/debug/app-debug.apk. This is a debug app intended for testing, not a Play Store release. Browser fallback: visit the same HTTPS URL directly.
