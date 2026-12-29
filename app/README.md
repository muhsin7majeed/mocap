# Mocap

Turn ordinary videos into animation for a rigged 3D character. Runs entirely in the browser: no uploads, no account.

    npm install
    npm run build && npm start     # http://127.0.0.1:5178

## Use
1. **Character**: open a rigged `.glb`. Joints match automatically; fix any by picking a body part and clicking its dot.
2. **Capture**: choose *Full body* or *Sitting, upper body* (legs stay seated, for filming at a desk). Then record with the webcam, or add videos. Mark each extra video as the *same moment from another angle* (best) or a *repeated performance*. Enter your height, or your hip-to-ankle length if you have measured it.
   **Phone as second camera**: Connect phone, scan the QR code, accept the certificate warning, tap Start camera. Both cameras drive the live preview, and Record captures on both; the phone keeps full quality and sends its video when you stop.
3. **Clean up**: drag misplaced dots, pin hands/feet/hips to exact spots, add a prop such as a car to pin against.
4. **Export**: a `.glb` with your character and the new animation, or the animation alone.

## Accuracy (rendered test clip with known motion, through the whole app)
Two cameras together 3.5 cm average joint error; one camera with three repeated takes 4.7 cm. Not yet measured on real people.

## Phone link
Phones only allow the camera on HTTPS pages, so the local server makes its own certificate (needs `openssl`) and opens port 5179 on your network while a phone is connected. The page is reachable only through the random link in the QR code, and nothing goes through the internet. If a firewall blocks it: `sudo ufw allow from 192.168.0.0/24 to any port 5179 proto tcp` (use your own network range).

MediaPipe's built-in usage reporting to Google is disabled in `tracker.ts` and blocked by the page's security policy.

## Fingers
*Track fingers* is on for the sitting mode and optional for full body. It needs finger bones: match each knuckle on the Character step (usually automatic) and the joints beyond follow. Live preview runs slower with it on.

- Best within about 2 m, with your hands turned a little sideways. Fingers pointing straight at the camera hide each other; a second camera at an angle fixes most of that.
- On the rendered test clips, joints are 15 to 20° off on average and fists read as partly open. Photos of real hands read much closer to fully closed. If a fist or grip matters, place a hand pose there.
- Hidden hands ease into a relaxed pose.
- *Hand poses* (Clean up) set a grip, fist, point and so on for part of the clip, on tracked or untracked hands. Poses live in `HAND_POSES` in `src/hands.ts`; adding an entry adds it to the menu.

## Adding a capture mode
Modes live in `src/modes.ts`. Each is one entry in `MODES`: a base pose plus the parts that follow the performer. The buttons, live view, solver and export pick it up by themselves.

    { id: "sit-head", label: "Sitting, head only", pose: "sit", track: ["head"] }

Parts: `hips torso head armL armR handL handR legL legR fingersL fingersR`. A new base pose is one entry in `POSES`, given as limb directions. Check with `bun tests/modes.ts`.

## Limits
- **Known issue:** with a real phone, the live view can connect but show a blank picture. The flow has only passed with a second desktop browser acting as the phone. Until it is fixed, film on the phone and load the file with Add videos.
- One person, whole body in view. Fingers and toes are not tracked.
- Characters must be `.glb` with a linked bone hierarchy. No auto-rigging, no FBX.
- Work is not saved between visits; export before closing.

## Code
`solver/` Rust solver compiled to `src/solver.wasm` (`npm run solver`), `tracker.ts` MediaPipe, `align.ts` syncing, `motion.ts` floor and foot contacts,
`rig.ts` retargeting and pins, `glb.ts` export, `main.ts` interface. Tests: `node tests/e2e.mjs two|repeat|live|car`, `node tests/solver.mjs`, `bun tests/warp.ts`, `bun tests/fuse.ts`, `node tests/phone.mjs`, `node tests/sit.mjs`, `node tests/hands.mjs two|one|front|live|poses` (make its clips with `experiments/01-solver/hands.py` and `render.py`)
(they use videos rendered by `../experiments/01-solver`; character and `car` checks use your own models in `tests/models/`).

Pose models and runtime: MediaPipe (Google). Sample character: Quaternius, CC0.
