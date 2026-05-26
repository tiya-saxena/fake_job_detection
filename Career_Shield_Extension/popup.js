const API_URL = "YOUR_DEPLOYED_URL_HERE";

document.addEventListener("DOMContentLoaded", function () {
  document.getElementById("grabBtn").addEventListener("click", grabFromPage);
  document.getElementById("analyzeBtn").addEventListener("click", analyzeJob);
});

function grabFromPage() {
  chrome.tabs.query({ active: true, currentWindow: true }, function (tabs) {
    chrome.scripting.executeScript({
      target: { tabId: tabs[0].id },
      func: extractJobText
    }, (results) => {
      if (results && results[0] && results[0].result) {
        document.getElementById("jobText").value = results[0].result;
      } else {
        alert("Manually paste karo!");
      }
    });
  });
}

function extractJobText() {
  let el = document.querySelector(".jobs-description__content") ||
    document.querySelector(".job-desc") ||
    document.querySelector("#jobDescriptionText") ||
    document.querySelector("main");
  return el ? el.innerText.substring(0, 2000) : document.body.innerText.substring(0, 2000);
}

function analyzeJob() {
  const text = document.getElementById("jobText").value.trim();
  if (!text || text.length < 50) { alert("Zyada text paste karo!"); return; }
  document.getElementById("loading").style.display = "block";
  document.getElementById("result").style.display = "none";
  setTimeout(() => {
    showResult(localAnalyze(text));
    document.getElementById("loading").style.display = "none";
  }, 800);
}

function localAnalyze(text) {
  const lower = text.toLowerCase();
  const redFlags = ["earn money", "guaranteed", "unlimited income", "easy money",
    "make money fast", "no experience", "weekly pay", "investment required", "pay to work"];
  let flagCount = redFlags.filter(f => lower.includes(f)).length;
  let exclamations = (text.match(/!/g) || []).length;
  let capsRatio = (text.match(/[A-Z]/g) || []).length / text.length;
  let hasSalary = /salary|ctc|lpa|per month|₹|\$/.test(lower);
  let hasCompany = /company|we are|about us|founded/.test(lower);
  let hasReqs = /require|degree|experience|skills/.test(lower);
  let wordCount = text.split(" ").length;
  let riskScore = Math.min(flagCount * 15 + (exclamations > 3 ? 20 : 0) + (capsRatio > 0.1 ? 15 : 0) + (!hasSalary ? 20 : 0) + (!hasCompany ? 15 : 0) + (!hasReqs ? 10 : 0) + (wordCount < 50 ? 10 : 0), 100);
  const isFake = riskScore >= 50;
  return {
    label: isFake ? "FAKE" : "REAL", confidence: isFake ? riskScore : 100 - riskScore,
    riskScore, flagCount, exclamations, capsRatio: Math.round(capsRatio * 100),
    hasSalary, hasCompany, hasReqs, wordCount,
    foundFlags: redFlags.filter(f => lower.includes(f))
  };
}

function showResult(r) {
  const resultDiv = document.getElementById("result");
  const isFake = r.label === "FAKE";
  resultDiv.className = "result " + (isFake ? "result-fake" : "result-real");
  resultDiv.innerHTML = `
    <div class="verdict ${isFake ? 'verdict-fake' : 'verdict-real'}">
      ${isFake ? "🚨 FAKE JOB!" : "✅ LOOKS REAL"}
    </div>
    <div class="confidence">Confidence: ${r.confidence}% | Risk: ${r.riskScore}/100</div>
    <div class="signals">
      <div class="signal-item">🚩 Red Flags: ${r.flagCount}</div>
      <div class="signal-item">❗ Exclamations: ${r.exclamations}</div>
      <div class="signal-item">🔠 CAPS: ${r.capsRatio}%</div>
      <div class="signal-item">💰 Salary: ${r.hasSalary ? "✅" : "❌ Missing"}</div>
      <div class="signal-item">🏢 Company: ${r.hasCompany ? "✅" : "❌ Missing"}</div>
      <div class="signal-item">📋 Requirements: ${r.hasReqs ? "✅" : "❌ Missing"}</div>
    </div>`;
  resultDiv.style.display = "block";
}