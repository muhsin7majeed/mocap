# Mocap

Motion capture for game characters, in the browser. Film yourself with a webcam or any camera, and get an animation on your own rigged `.glb` character. Everything runs on your computer.

    cd app
    npm install
    npm run build && npm start     # http://127.0.0.1:5178

- [`app/`](app/README.md): the web app: joint matching, live preview, multi-angle capture, clean up, contact pins and GLB export.
- [`experiments/01-solver/`](experiments/01-solver/README.md): the accuracy tests behind it, using clips with known motion.

**Status:** early. About 3.5 cm average joint error with two cameras on rendered test clips; not yet measured on real people. The phone-as-live-camera link has a [known issue](app/README.md#limits).

MIT licensed. Third-party parts keep their own licences: MediaPipe's runtime and pose models (Google, Apache 2.0), Draco decoders (Google, Apache 2.0) and a sample character by Quaternius (CC0).
