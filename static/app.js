const fileInput = document.getElementById("file");
const preview = document.getElementById("preview");
const runBtn = document.getElementById("run");
const result = document.getElementById("result");
const labelEl = document.getElementById("label");
const confEl = document.getElementById("conf");
const top3El = document.getElementById("top3");
const chart = document.getElementById("chart");

let selectedFile = null;

fileInput.addEventListener("change", () => {
  selectedFile = fileInput.files[0] || null;
  runBtn.disabled = !selectedFile;
  if (!selectedFile) {
    preview.hidden = true;
    return;
  }
  const url = URL.createObjectURL(selectedFile);
  preview.src = url;
  preview.hidden = false;
});

runBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  runBtn.disabled = true;
  runBtn.textContent = "Распознавание…";
  try {
    const body = new FormData();
    body.append("file", selectedFile);
    const invertEl = document.getElementById("invert");
    if (invertEl) body.append("invert", invertEl.value);
    const resp = await fetch("/predict", { method: "POST", body });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Ошибка запроса");
    showResult(data);
  } catch (err) {
    alert(err.message || String(err));
  } finally {
    runBtn.disabled = !selectedFile;
    runBtn.textContent = "Распознать";
  }
});

function showResult(data) {
  result.hidden = false;
  labelEl.textContent = data.predicted_class;
  confEl.textContent = `уверенность ${(data.confidence * 100).toFixed(1)}%`;
  top3El.innerHTML = "";
  (data.top3 || []).forEach((item) => {
    const li = document.createElement("li");
    li.textContent = `${item.class}: ${(item.probability * 100).toFixed(1)}%`;
    top3El.appendChild(li);
  });
  drawChart(data.probabilities || {});
}

function drawChart(probs) {
  const ctx = chart.getContext("2d");
  const entries = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  const w = chart.width;
  const h = chart.height;
  ctx.clearRect(0, 0, w, h);
  const barH = Math.floor(h / entries.length) - 4;
  entries.forEach(([name, p], i) => {
    const y = i * (barH + 4);
    const bw = Math.max(2, Math.floor(p * (w - 140)));
    ctx.fillStyle = "#0f6a5a";
    ctx.fillRect(130, y, bw, barH);
    ctx.font = "12px Segoe UI";
    const label = `${(p * 100).toFixed(1)}%`;
    const tw = ctx.measureText(label).width;
    let tx = 130 + bw + 6;
    if (tx + tw > w - 2) {
      tx = 130 + bw - tw - 6; // не влезло справа — пишем поверх столбца
      ctx.fillStyle = "#ffffff";
    } else {
      ctx.fillStyle = "#1c2430";
    }
    ctx.fillText(label, tx, y + barH - 4);
    ctx.fillStyle = "#1c2430";
    ctx.fillText(name, 4, y + barH - 4);
  });
}
