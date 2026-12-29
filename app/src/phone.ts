import qrcode from "qrcode-generator";
/** The laptop's side of the phone link. Talks only to the app's own local server. */
export interface PhoneInfo { url: string; ip: string; ips: string[]; port: number }
export class Phone {
  info: PhoneInfo | null = null; state: "off" | "waiting" | "joined" | "live" = "off"; receiving = false; recording = false; video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, autoplay: true });
  private es: EventSource | null = null; private pc: RTCPeerConnection | null = null; private ice: RTCIceCandidateInit[] = [];
  constructor(private changed: () => void, private onTake: (f: File, session: string, startedAt: number) => void, private onFail: () => void) { }
  say(m: unknown) { return fetch("api/say", { method: "POST", body: JSON.stringify(m) }).catch(() => null); }
  async open(ip?: string) {
    const r = await fetch("api/phone", { method: "POST", body: JSON.stringify({ ip }) }).catch(() => null), d = r?.headers.get("content-type")?.includes("json") ? await r.json() : null;
    if (!r?.ok || !d?.url) throw new Error(d?.error ?? "Phone cameras need the app's own server. Start it with: npm start"); this.info = d; if (this.state === "off") this.state = "waiting"; if (!this.es) this.listen(); this.changed();
  }
  private listen() {
    this.es = new EventSource("api/events"); this.es.onmessage = e => { void this.handle(JSON.parse(e.data)).catch(err => console.warn("phone link", err)); };
  }
  private async handle(m: { type: string; sdp: RTCSessionDescriptionInit; c: RTCIceCandidateInit; id: string; session: string; startedAt: number }) {
    if (m.type === "here") { this.state = "joined"; this.changed(); }
    else if (m.type === "gone") { this.drop(); this.state = "waiting"; if (this.recording || this.receiving) { this.recording = this.receiving = false; this.onFail(); } this.changed(); }
    else if (m.type === "replaced") { this.es?.close(); this.es = null; this.drop(); this.state = "off"; this.info = null; this.changed(); }
    else if (m.type === "offer") {
      this.drop(); const pc = this.pc = new RTCPeerConnection({ iceServers: [] }); pc.onicecandidate = e => { if (e.candidate) void this.say({ type: "ice", c: e.candidate }); };
      pc.ontrack = e => { this.video.srcObject = e.streams[0] ?? new MediaStream([e.track]); void this.video.play().catch(() => { /* resumes when visible */ }); };
      pc.onconnectionstatechange = () => { if (pc !== this.pc) return; this.state = pc.connectionState === "connected" ? "live" : "joined"; this.changed(); };
      await pc.setRemoteDescription(m.sdp); for (const c of this.ice) await pc.addIceCandidate(c); this.ice = []; await pc.setLocalDescription(); await this.say({ type: "answer", sdp: pc.localDescription });
    } else if (m.type === "ice") { if (this.pc?.remoteDescription) await this.pc.addIceCandidate(m.c); else this.ice.push(m.c); }
    else if (m.type === "recording") this.recording = true;
    else if (m.type === "failed") { this.receiving = false; this.onFail(); this.changed(); }
    else if (m.type === "take") { const b = await (await fetch(`api/take/${m.id}`)).blob(); this.recording = this.receiving = false; this.onTake(new File([b], "Phone", { type: b.type }), m.session, m.startedAt); this.changed(); }
  }
  private drop() { this.pc?.close(); this.pc = null; this.video.srcObject = null; }
  close() { this.es?.close(); this.es = null; this.drop(); this.info = null; this.state = "off"; void fetch("api/phone", { method: "POST", body: JSON.stringify({ close: true }) }).catch(() => null); this.changed(); }
  code(): HTMLCanvasElement {
    const q = qrcode(0, "M"); q.addData(this.info!.url); q.make(); const n = q.getModuleCount(), s = 6, m = 4, c = document.createElement("canvas"); c.width = c.height = (n + 2 * m) * s; const g = c.getContext("2d")!; g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.fillStyle = "#000";
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (q.isDark(y, x)) g.fillRect((x + m) * s, (y + m) * s, s, s); c.setAttribute("role", "img"); c.setAttribute("aria-label", "QR code for the phone camera page"); return c;
  }
}
