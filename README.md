# Mocap

Motion capture for game characters, in the browser. Film yourself with a webcam or any camera, and get an animation on your own rigged `.glb` character. Everything runs on your computer.

![A seated character copying the performer live, fingers included](docs/live.png)

    cd app
    npm install
    npm run build && npm start     # http://127.0.0.1:5178

- [`app/`](app/README.md): the web app: joint matching, live preview, multi-angle capture, clean up, contact pins and GLB export.
- [`experiments/01-solver/`](experiments/01-solver/README.md): the accuracy tests behind it, using clips with known motion.

## How it works

**1. Match your character's joints.** Most rigs are matched automatically.

![Joints matched on the sample character](docs/character.png)

**2. Capture.** Use a webcam live, or add videos from one or more angles. Film the full body, or just the upper body while sitting, with optional finger tracking.

**3. Clean up.** Drag any misplaced dot, pin hands or feet to exact spots, and set hand poses.

![Motion built from two camera angles, ready to clean up](docs/cleanup.png)

**4. Export** a `.glb` with the animation added to your character.

The performer in these pictures is a rendered test figure.

**Status:** early. About 3.5 cm average joint error with two cameras on rendered test clips; not yet measured on real people. The phone-as-live-camera link has a [known issue](app/README.md#limits).

MIT licensed. Third-party parts keep their own licences: MediaPipe's runtime and pose models (Google, Apache 2.0), Draco decoders (Google, Apache 2.0) and a sample character by Quaternius (CC0).
