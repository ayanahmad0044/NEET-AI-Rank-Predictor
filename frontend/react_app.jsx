import { useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

export default function App() {
  const [form, setForm] = useState({
    marks: 620,
    category: "GEN",
    state: "Karnataka",
    quota: "AIQ",
    year: 2026,
    budget_lakh: 10,
    interest: "clinical",
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  async function runPipeline() {
    setLoading(true);
    try {
      const rankRes = await fetch(`${API_BASE}/predict-rank`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          marks: Number(form.marks),
          category: form.category,
          year: Number(form.year),
        }),
      });
      const rank = await rankRes.json();

      const collegeRes = await fetch(`${API_BASE}/predict-colleges`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          predicted_rank: rank.predicted_rank,
          category: form.category,
          state: form.state,
          quota: form.quota,
          year: Number(form.year),
          top_n: 15,
        }),
      });
      const colleges = await collegeRes.json();

      const fieldRes = await fetch(`${API_BASE}/recommend-field`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          predicted_rank: rank.predicted_rank,
          budget_lakh: Number(form.budget_lakh),
          interest: form.interest,
        }),
      });
      const fields = await fieldRes.json();
      setResult({ rank, colleges, fields });
    } finally {
      setLoading(false);
    }
  }

  return (
    <main style={{ maxWidth: 900, margin: "0 auto", padding: 20 }}>
      <h1>NEETRankAI Dashboard</h1>
      <div style={{ display: "grid", gap: 10, gridTemplateColumns: "1fr 1fr" }}>
        {Object.keys(form).map((key) => (
          <label key={key}>
            {key}
            <input
              value={form[key]}
              onChange={(e) => setForm({ ...form, [key]: e.target.value })}
              style={{ width: "100%" }}
            />
          </label>
        ))}
      </div>
      <button onClick={runPipeline} disabled={loading} style={{ marginTop: 12 }}>
        {loading ? "Running..." : "Predict"}
      </button>
      {result && (
        <section style={{ marginTop: 20 }}>
          <h3>Rank</h3>
          <pre>{JSON.stringify(result.rank, null, 2)}</pre>
          <h3>Top Colleges</h3>
          <pre>{JSON.stringify(result.colleges, null, 2)}</pre>
          <h3>Field Suggestions</h3>
          <pre>{JSON.stringify(result.fields, null, 2)}</pre>
        </section>
      )}
    </main>
  );
}
