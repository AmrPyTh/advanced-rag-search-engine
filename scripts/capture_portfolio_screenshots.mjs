import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";


const debugBase = process.argv[2] ?? "http://127.0.0.1:9222";
const outputDirectory = resolve(process.argv[3] ?? "docs/images");
mkdirSync(outputDirectory, { recursive: true });

const delay = (milliseconds) => new Promise((resolveDelay) => setTimeout(resolveDelay, milliseconds));

async function pageTarget() {
  for (let attempt = 0; attempt < 40; attempt += 1) {
    try {
      const targets = await (await fetch(`${debugBase}/json/list`)).json();
      const target = targets.find((item) => item.type === "page" && item.url.includes("127.0.0.1:8501"));
      if (target) return target;
    } catch {
      // Edge may still be opening its debugging endpoint.
    }
    await delay(500);
  }
  throw new Error("Streamlit Edge target did not become available");
}

const target = await pageTarget();
const socket = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolveOpen, rejectOpen) => {
  socket.onopen = resolveOpen;
  socket.onerror = () => rejectOpen(new Error("CDP WebSocket failed to open"));
});

let commandId = 0;
const pending = new Map();
socket.onmessage = (event) => {
  const message = JSON.parse(event.data);
  if (!message.id || !pending.has(message.id)) return;
  const { resolve: resolveCommand, reject } = pending.get(message.id);
  pending.delete(message.id);
  if (message.error) reject(new Error(JSON.stringify(message.error)));
  else resolveCommand(message.result);
};

function command(method, params = {}) {
  const id = ++commandId;
  const promise = new Promise((resolveCommand, reject) => pending.set(id, { resolve: resolveCommand, reject }));
  socket.send(JSON.stringify({ id, method, params }));
  return promise;
}

async function evaluate(expression) {
  const result = await command("Runtime.evaluate", {
    expression,
    awaitPromise: true,
    returnByValue: true,
  });
  if (result.exceptionDetails) throw new Error("Browser evaluation failed");
  return result.result.value;
}

async function waitFor(expression, label) {
  for (let attempt = 0; attempt < 60; attempt += 1) {
    if (await evaluate(expression)) return;
    await delay(500);
  }
  throw new Error(`Timed out waiting for ${label}`);
}

async function screenshot(name) {
  const result = await command("Page.captureScreenshot", {
    format: "png",
    fromSurface: true,
    captureBeyondViewport: false,
  });
  writeFileSync(resolve(outputDirectory, name), Buffer.from(result.data, "base64"));
}

await command("Page.enable");
await command("Runtime.enable");
await command("Emulation.setDeviceMetricsOverride", {
  width: 1440,
  height: 1000,
  deviceScaleFactor: 1,
  mobile: false,
});

await waitFor(
  `document.body.innerText.includes("Advanced RAG Search Engine") &&
   document.body.innerText.includes("Synthetic offline demo backend") &&
   document.querySelector("textarea") !== null`,
  "the synthetic Streamlit application",
);
await evaluate("window.scrollTo(0, 0); true");
await delay(1000);
await screenshot("application-overview.png");

await evaluate(`(() => {
  const textarea = document.querySelector("textarea");
  const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set;
  setter.call(textarea, "What is multi-head attention?");
  textarea.dispatchEvent(new Event("input", { bubbles: true }));
  const button = [...document.querySelectorAll("button")].find((item) => item.innerText.includes("Generate Answer"));
  if (!button) throw new Error("Generate Answer button not found");
  button.click();
  return true;
})()`);
await waitFor(
  `document.body.innerText.includes("Synthetic grounded smoke-test answer.") &&
   document.body.innerText.includes("End-to-end latency")`,
  "the synthetic answer",
);
await evaluate(`(() => {
  for (const details of document.querySelectorAll("details")) details.open = true;
  const heading = [...document.querySelectorAll("h2, h3")].find((item) => item.innerText === "Answer");
  if (heading) heading.scrollIntoView({ block: "start" });
  return true;
})()`);
await delay(1000);
await screenshot("answer-and-citations.png");

await evaluate(`(() => {
  const tab = [...document.querySelectorAll('[role="tab"]')].find((item) => item.innerText.includes("Evaluation dashboard"));
  if (!tab) throw new Error("Evaluation dashboard tab not found");
  tab.click();
  window.scrollTo(0, 0);
  return true;
})()`);
await waitFor(
  `document.body.innerText.includes("Frozen evaluation dashboard") &&
   document.body.innerText.includes("Precision@10")`,
  "the evaluation dashboard",
);
await delay(1000);
await screenshot("evaluation-dashboard.png");

socket.close();
console.log(JSON.stringify({ status: "passed", screenshots: 3, live_requests: 0 }));
