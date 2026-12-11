
"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowLeft,
  Trash2,
  RefreshCw,
  FileImage,
  Clock,
  CheckCircle2,
  AlertTriangle,
} from "lucide-react";

const API = "http://127.0.0.1:8000";

type Analysis = {
  id: number;
  filename: string;
  prediction: string;
  confidence: number;
  probabilities: {
    NORMAL: number;
    PNEUMONIA: number;
  };
  created_at: string;
};

export default function HistoryPage() {
  const [history, setHistory] = useState<Analysis[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadHistory() {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(`${API}/history?limit=200`);

      if (!response.ok) {
        throw new Error("Unable to load analysis history.");
      }

      const data = await response.json();
      setHistory(data.history || []);
    } catch {
      setError("Could not connect to the backend.");
    } finally {
      setLoading(false);
    }
  }

  async function deleteRecord(id: number) {
    if (!confirm("Delete this analysis record?")) return;

    try {
      const response = await fetch(`${API}/history/${id}`, {
        method: "DELETE",
      });

      if (!response.ok) throw new Error();

      setHistory((previous) =>
        previous.filter((item) => item.id !== id)
      );
    } catch {
      alert("Unable to delete record.");
    }
  }

  async function clearHistory() {
    if (!history.length) return;

    if (!confirm("Delete ALL analysis history?")) return;

    try {
      const response = await fetch(`${API}/history`, {
        method: "DELETE",
      });

      if (!response.ok) throw new Error();

      setHistory([]);
    } catch {
      alert("Unable to clear history.");
    }
  }

  useEffect(() => {
    loadHistory();
  }, []);

  const pneumoniaCount = history.filter(
    (item) => item.prediction === "PNEUMONIA"
  ).length;

  const normalCount = history.filter(
    (item) => item.prediction === "NORMAL"
  ).length;

  return (
    <main className="min-h-screen bg-[#080d19] text-white p-6 md:p-10">
      <div className="max-w-7xl mx-auto">

        <Link
          href="/"
          className="inline-flex items-center gap-2 text-sm text-slate-400 hover:text-cyan-400 mb-8"
        >
          <ArrowLeft size={17} />
          Back to Dashboard
        </Link>

        <div className="flex flex-wrap justify-between items-center gap-4 mb-8">
          <div>
            <p className="text-cyan-400 text-xs font-bold tracking-widest mb-2">
              PNEUMOVISION AI
            </p>

            <h1 className="text-3xl md:text-4xl font-bold">
              Analysis History
            </h1>

            <p className="text-slate-400 mt-2">
              Review previous chest X-ray analysis records.
            </p>
          </div>

          <div className="flex gap-3">
            <button
              onClick={loadHistory}
              className="flex items-center gap-2 px-4 py-3 rounded-xl border border-slate-700 hover:bg-slate-800"
            >
              <RefreshCw size={16} />
              Refresh
            </button>

            <button
              onClick={clearHistory}
              disabled={history.length === 0}
              className="flex items-center gap-2 px-4 py-3 rounded-xl bg-red-500/10 text-red-400 border border-red-500/20 hover:bg-red-500/20 disabled:opacity-40"
            >
              <Trash2 size={16} />
              Clear All
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-5 mb-8">

          <StatCard
            title="Total Analyses"
            value={history.length}
            icon={<Activity />}
          />

          <StatCard
            title="Normal Results"
            value={normalCount}
            icon={<CheckCircle2 />}
          />

          <StatCard
            title="Pneumonia Results"
            value={pneumoniaCount}
            icon={<AlertTriangle />}
          />

        </div>

        <section className="bg-[#101b2b] border border-slate-800 rounded-2xl overflow-hidden">

          <div className="p-5 border-b border-slate-800 flex justify-between">
            <h2 className="font-semibold text-lg">
              Previous Analyses
            </h2>

            <span className="text-sm text-slate-400">
              {history.length} Records
            </span>
          </div>

          {loading ? (
            <div className="p-12 text-center text-slate-400">
              Loading history...
            </div>
          ) : error ? (
            <div className="p-12 text-center text-red-400">
              {error}
              <button
                onClick={loadHistory}
                className="block mx-auto mt-4 text-cyan-400"
              >
                Try Again
              </button>
            </div>
          ) : history.length === 0 ? (
            <div className="p-14 text-center">
              <FileImage
                size={40}
                className="mx-auto text-slate-600 mb-4"
              />
              <h3 className="text-lg font-semibold">
                No Analysis Records
              </h3>
              <p className="text-slate-400 text-sm mt-2">
                Your completed predictions will appear here.
              </p>
              <Link
                href="/"
                className="inline-block mt-5 bg-cyan-500 text-black font-semibold px-5 py-3 rounded-xl"
              >
                Start New Analysis
              </Link>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left min-w-[750px]">
                <thead className="bg-[#0c1524] text-slate-400 text-xs uppercase">
                  <tr>
                    <th className="p-5">ID</th>
                    <th className="p-5">File</th>
                    <th className="p-5">Prediction</th>
                    <th className="p-5">Confidence</th>
                    <th className="p-5">Date</th>
                    <th className="p-5">Action</th>
                  </tr>
                </thead>

                <tbody>
                  {history.map((item) => (
                    <tr
                      key={item.id}
                      className="border-t border-slate-800 hover:bg-slate-800/40"
                    >
                      <td className="p-5 text-slate-400">
                        #{item.id}
                      </td>

                      <td className="p-5">
                        <div className="flex items-center gap-2">
                          <FileImage
                            size={17}
                            className="text-cyan-400"
                          />
                          <span className="max-w-[180px] truncate">
                            {item.filename}
                          </span>
                        </div>
                      </td>

                      <td className="p-5">
                        <span
                          className={`px-3 py-1 rounded-full text-xs font-bold ${
                            item.prediction === "NORMAL"
                              ? "bg-emerald-500/10 text-emerald-400"
                              : "bg-amber-500/10 text-amber-400"
                          }`}
                        >
                          {item.prediction}
                        </span>
                      </td>

                      <td className="p-5 font-semibold">
                        {item.confidence.toFixed(2)}%
                      </td>

                      <td className="p-5 text-sm text-slate-400">
                        <div className="flex items-center gap-2">
                          <Clock size={14} />
                          {new Date(item.created_at).toLocaleString()}
                        </div>
                      </td>

                      <td className="p-5">
                        <button
                          onClick={() => deleteRecord(item.id)}
                          className="text-red-400 hover:text-red-300"
                          title="Delete record"
                        >
                          <Trash2 size={17} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

        </section>

        <p className="text-center text-xs text-slate-600 mt-8">
          PneumoVision AI · Research Prototype · Not for clinical diagnosis
        </p>

      </div>
    </main>
  );
}

function StatCard({
  title,
  value,
  icon,
}: {
  title: string;
  value: number;
  icon: React.ReactNode;
}) {
  return (
    <div className="bg-[#101b2b] border border-slate-800 rounded-2xl p-6">
      <div className="flex justify-between items-center">
        <p className="text-slate-400 text-sm">{title}</p>
        <span className="text-cyan-400">{icon}</span>
      </div>
      <p className="text-3xl font-bold mt-4">{value}</p>
    </div>
  );
}
