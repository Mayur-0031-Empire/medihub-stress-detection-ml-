const net = require("node:net");

const THINKGEAR_HOST = process.env.THINKGEAR_HOST || "127.0.0.1";
const THINKGEAR_PORT = Number(process.env.THINKGEAR_PORT || 13854);
const MEDIHUB_API = process.env.MEDIHUB_API || "http://127.0.0.1:5000/api/eeg/predict";
const MEDIHUB_ACCESS_TOKEN = process.env.MEDIHUB_ACCESS_TOKEN || "";
const SAMPLE_RATE = Number(process.env.EEG_SAMPLE_RATE || 512);
const WINDOW_SIZE = Number(process.env.EEG_WINDOW_SIZE || 256);
const POST_INTERVAL_MS = Number(process.env.EEG_POST_INTERVAL_MS || 1000);

let buffer = [];
let latestAttention = null;
let latestMeditation = null;
let latestPoorSignal = null;
let lastPostAt = 0;

function parseLines(chunk, onJson) {
  parseLines.pending = `${parseLines.pending || ""}${chunk}`;
  const lines = parseLines.pending.split(/\r?\n/);
  parseLines.pending = lines.pop() || "";

  for (const line of lines) {
    if (!line.trim()) continue;
    try {
      onJson(JSON.parse(line));
    } catch (_error) {
      // ThinkGear can emit partial/noisy lines; ignore those and keep streaming.
    }
  }
}

async function postPrediction() {
  if (!MEDIHUB_ACCESS_TOKEN) {
    console.error("Set MEDIHUB_ACCESS_TOKEN to a logged-in patient/admin access token.");
    return;
  }

  const now = Date.now();
  if (now - lastPostAt < POST_INTERVAL_MS || buffer.length < 64) return;
  lastPostAt = now;

  const samples = buffer.slice(-WINDOW_SIZE);
  try {
    const response = await fetch(MEDIHUB_API, {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${MEDIHUB_ACCESS_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        samples,
        attention: latestAttention,
        meditation: latestMeditation,
        poorSignal: latestPoorSignal,
        sampleRate: SAMPLE_RATE,
      }),
    });
    const body = await response.json().catch(() => null);
    if (!response.ok) {
      console.error("MediHub rejected EEG payload:", response.status, body || response.statusText);
      return;
    }
    const prediction = body?.data?.prediction;
    if (prediction) {
      console.log(
        `Stress: ${prediction.stressLevel} (${prediction.label}), confidence ${Math.round(
          (prediction.confidence || 0) * 100,
        )}% via ${prediction.source || "unknown"}`,
      );
    }
  } catch (error) {
    console.error("Could not post EEG samples:", error.message);
  }
}

function handleThinkGearPacket(packet) {
  if (Number.isFinite(packet.rawEeg)) {
    buffer.push(Number(packet.rawEeg));
    buffer = buffer.slice(-WINDOW_SIZE * 4);
    void postPrediction();
  }

  if (packet.eSense) {
    latestAttention = Number.isFinite(packet.eSense.attention) ? packet.eSense.attention : latestAttention;
    latestMeditation = Number.isFinite(packet.eSense.meditation) ? packet.eSense.meditation : latestMeditation;
  }

  if (Number.isFinite(packet.poorSignalLevel)) {
    latestPoorSignal = packet.poorSignalLevel;
  }
}

function connect() {
  const socket = net.createConnection({ host: THINKGEAR_HOST, port: THINKGEAR_PORT }, () => {
    console.log(`Connected to ThinkGear at ${THINKGEAR_HOST}:${THINKGEAR_PORT}`);
    socket.write(JSON.stringify({ enableRawOutput: true, format: "Json" }) + "\n");
  });

  socket.on("data", (chunk) => parseLines(chunk.toString("utf8"), handleThinkGearPacket));
  socket.on("error", (error) => {
    console.error("ThinkGear connection error:", error.message);
  });
  socket.on("close", () => {
    console.log("ThinkGear connection closed. Reconnecting in 3 seconds...");
    setTimeout(connect, 3000);
  });
}

connect();
