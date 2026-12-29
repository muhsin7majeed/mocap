// Serves the app to this computer only. When asked, also opens one HTTPS page for a phone on the same Wi-Fi.
// The phone page sits behind a random link (the QR code), can't reach anything else, and closes with the app.
import http from "node:http"; import https from "node:https"; import fs from "node:fs"; import os from "node:os"; import path from "node:path"; import { randomBytes } from "node:crypto"; import { execFileSync } from "node:child_process";
const HERE = import.meta.dirname, DIST = path.join(HERE, "../dist"), CERT = path.join(HERE, "../.cert"), MAX = 400e6;
const MIME = { html: "text/html; charset=utf-8", js: "text/javascript", css: "text/css", wasm: "application/wasm", json: "application/json", glb: "model/gltf-binary" };

export function addresses() {
  return Object.entries(os.networkInterfaces()).filter(([n]) => !/^(lo|docker|br-|veth|virbr|tun|tap|tailscale|wg|zt)/.test(n)).flatMap(([, a]) => a).filter(a => a.family === "IPv4" && !a.internal).map(a => a.address);
}
function certificate(ip) {
  const k = path.join(CERT, `${ip}.key`), c = path.join(CERT, `${ip}.crt`);
  if (!fs.existsSync(c) || Date.now() - fs.statSync(c).mtimeMs > 300 * 864e5) {
    fs.mkdirSync(CERT, { recursive: true, mode: 0o700 });
    execFileSync("openssl", ["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "397", "-subj", "/CN=Mocap on this computer", "-addext", `subjectAltName=IP:${ip}`, "-keyout", k, "-out", c], { stdio: "pipe" }); fs.chmodSync(k, 0o600);
  }
  return { key: fs.readFileSync(k), cert: fs.readFileSync(c) };
}
const json = (r, d, code = 200) => { r.writeHead(code, { "content-type": "application/json", "cache-control": "no-store" }); r.end(JSON.stringify(d)); };
const body = (q, max) => new Promise((ok, no) => { const p = []; let n = 0; q.on("data", d => { n += d.length; if (n > max) { no(new Error("too large")); q.destroy(); } else p.push(d); }); q.on("end", () => ok(Buffer.concat(p))); q.on("error", no); });

export function start({ port = 5178, lanPort = 5179, host } = {}) {
  let lan = null, token = "", takes = new Map(); const line = { desk: null, phone: null };
  const send = (who, m) => { line[who]?.write(`data: ${JSON.stringify(m)}\n\n`); return !!line[who]; };
  const listen = (who, q, r) => {
    const other = who === "desk" ? "phone" : "desk"; if (line[who]) { line[who].write(`data: {"type":"replaced"}\n\n`); line[who].end(); }
    r.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-store" }); r.write(": hi\n\n"); line[who] = r; const beat = setInterval(() => r.write(": still here\n\n"), 10000);
    q.on("close", () => { clearInterval(beat); if (line[who] === r) { line[who] = null; send(other, { type: "gone" }); } }); send(other, { type: "here" }); if (line[other]) send(who, { type: "here" });
  };
  const closeLan = () => { lan?.closeAllConnections(); lan?.close(); lan = null; token = ""; };
  const phone = async (q, r) => {
    const [, t, what = ""] = q.url.split("?")[0].split("/"); if (!token || t !== token) { r.writeHead(404); return r.end(); }
    if (q.method === "GET" && !what) { r.writeHead(200, { "content-type": MIME.html, "cache-control": "no-store", "referrer-policy": "no-referrer", "content-security-policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; media-src blob:; form-action 'none'; base-uri 'none'" }); return r.end(fs.readFileSync(path.join(HERE, "phone.html"))); }
    if (q.method === "GET" && what === "events") return listen("phone", q, r);
    if (q.method === "GET" && what === "now") return json(r, { now: Date.now() });
    if (q.method === "POST" && what === "say") { send("desk", JSON.parse(await body(q, 1e6))); return json(r, {}); }
    if (q.method === "POST" && what === "take") { const u = new URL(q.url, "http://x").searchParams, d = await body(q, MAX), id = randomBytes(8).toString("hex"); if (takes.size > 3) takes.delete(takes.keys().next().value); takes.set(id, { d, type: /^video\/(mp4|webm)/.test(q.headers["content-type"]) ? q.headers["content-type"] : "video/mp4" }); send("desk", { type: "take", id, session: u.get("session"), startedAt: +u.get("startedAt") }); return json(r, {}); }
    r.writeHead(404); r.end();
  };
  const desk = async (q, r) => {
    // refuse other websites that try to talk to this port through the browser
    const h = (q.headers.host ?? "").replace(/:\d+$/, ""), o = q.headers.origin; if (!["127.0.0.1", "localhost"].includes(h) || (o && !/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/.test(o))) { r.writeHead(403); return r.end(); }
    const p = decodeURIComponent(q.url.split("?")[0]);
    if (p === "/api/events") return listen("desk", q, r);
    if (p === "/api/say" && q.method === "POST") return json(r, { ok: send("phone", JSON.parse(await body(q, 1e6))) });
    if (p === "/api/phone" && q.method === "POST") {
      const { ip: want, close } = JSON.parse(await body(q, 1e4) || "{}"); if (close) { closeLan(); return json(r, {}); }
      const ips = host ? [host] : addresses(), ip = ips.includes(want) ? want : ips[0]; if (!ip) return json(r, { error: "This computer isn't on a network. Connect it to the same Wi-Fi as your phone." }, 409);
      if (!lan || lan.ip !== ip) { closeLan(); let c; try { c = certificate(ip); } catch { return json(r, { error: "Couldn't make a secure certificate. Install OpenSSL and try again." }, 500); }
        const s = https.createServer(c, (a, b) => phone(a, b).catch(() => { if (!b.headersSent) b.writeHead(400); b.end(); })); s.requestTimeout = 0; await new Promise((ok, no) => { s.once("error", no); s.listen(lanPort, ip, ok); }); s.ip = ip; lan = s; token = randomBytes(16).toString("hex"); }
      return json(r, { url: `https://${ip}:${lanPort}/${token}/`, ip, ips, port: lanPort, connected: !!line.phone });
    }
    if (p.startsWith("/api/take/")) { const t = takes.get(p.slice(10)); if (!t) { r.writeHead(404); return r.end(); } takes.delete(p.slice(10)); r.writeHead(200, { "content-type": t.type, "cache-control": "no-store" }); return r.end(t.d); }
    const f = path.join(DIST, p === "/" ? "index.html" : p); if (!f.startsWith(DIST + path.sep)) { r.writeHead(404); return r.end(); }
    fs.stat(f, (e, s) => { if (e || !s.isFile()) { r.writeHead(404); return r.end(); } r.writeHead(200, { "content-type": MIME[f.split(".").pop()] ?? "application/octet-stream", "content-length": s.size, "cache-control": /assets\//.test(p) ? "max-age=31536000, immutable" : "no-cache" }); fs.createReadStream(f).pipe(r); });
  };
  const srv = http.createServer((q, r) => desk(q, r).catch(e => { console.error(e.message); if (!r.headersSent) json(r, { error: e.code === "EADDRINUSE" ? `Port ${lanPort} is already in use by another program.` : "Something went wrong in the local server." }, 500); else r.end(); }));
  return new Promise((ok, no) => { srv.once("error", no); srv.listen(port, "127.0.0.1", () => ok({ close: () => { closeLan(); srv.closeAllConnections(); srv.close(); } })); });
}
if (process.argv[1] === import.meta.filename) {
  const port = +(process.env.PORT ?? 5178);
  if (!fs.existsSync(path.join(DIST, "index.html"))) { console.error("Run `npm run build` first."); process.exit(1); }
  start({ port, lanPort: port + 1 }).then(() => console.log(`Mocap is running at http://127.0.0.1:${port}`), e => { console.error(e.code === "EADDRINUSE" ? `Port ${port} is in use. Mocap may already be running at http://127.0.0.1:${port}` : e.message); process.exit(1); });
}
