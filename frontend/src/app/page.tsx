
"use client";

import { useState, useEffect, useRef, type DragEvent } from "react";
import {
  Activity,
  BrainCircuit,
  LayoutDashboard,
  ScanLine,
  Clock3,
  Settings,
  Bell,
  Search,
  UploadCloud,
  FileImage,
  CheckCircle2,
  AlertCircle,
  Loader2,
  ArrowUpRight,
  ShieldCheck,
  HeartPulse,
  Stethoscope,
  Menu,
  X,
  RefreshCw,
} from "lucide-react";

interface PredictionResult {
  success: boolean;
  filename: string;
  prediction: string;
  confidence: number;
  probabilities: {
    NORMAL: number;
    PNEUMONIA: number;
  };
  notice: string;
}

interface GradCamResult {
  success: boolean;
  filename: string;
  prediction: string;
  confidence: number;
  heatmap: string;
  overlay: string;
  notice: string;
}

const API_URL = "http://127.0.0.1:8000";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [gradcamResult, setGradcamResult] = useState<GradCamResult | null>(null);
  const [gradcamError, setGradcamError] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const [mobileMenu, setMobileMenu] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  function selectFile(selected: File | undefined) {
    if (!selected) return;

    if (!["image/jpeg", "image/png"].includes(selected.type)) {
      setError("Please select a JPG, JPEG or PNG image.");
      return;
    }

    if (selected.size > 10 * 1024 * 1024) {
      setError("Image size must be below 10 MB.");
      return;
    }

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setGradcamResult(null);
    setGradcamError("");
    setError("");
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    selectFile(event.dataTransfer.files[0]);
  }

  async function analyzeImage() {
    if (!file) {
      setError("Please upload a chest X-ray first.");
      return;
    }

    setLoading(true);
    setError("");
    setGradcamError("");
    setResult(null);
    setGradcamResult(null);

    try {
      // STEP 1: Prediction
      const predictionForm = new FormData();
      predictionForm.append("file", file);

      const predictionResponse = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: predictionForm,
      });

      const predictionData = await predictionResponse.json();

      if (!predictionResponse.ok) {
        throw new Error(predictionData.detail || "Prediction failed.");
      }

      setResult(predictionData as PredictionResult);

      // STEP 2: Grad-CAM
      const gradcamForm = new FormData();
      gradcamForm.append("file", file);

      try {
        const gradcamResponse = await fetch(`${API_URL}/gradcam`, {
          method: "POST",
          body: gradcamForm,
        });

        const gradcamData = await gradcamResponse.json();

        if (!gradcamResponse.ok) {
          throw new Error(
            gradcamData.detail || "Grad-CAM generation failed."
          );
        }

        setGradcamResult(gradcamData as GradCamResult);
      } catch (gradcamErr) {
        setGradcamError(
          gradcamErr instanceof Error
            ? gradcamErr.message
            : "Grad-CAM could not be generated."
        );
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not connect to the AI server."
      );
    } finally {
      setLoading(false);
    }
  }

  function resetAnalysis() {
    setFile(null);
    setPreview("");
    setResult(null);
    setGradcamResult(null);
    setGradcamError("");
    setError("");

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }

  const isPneumonia = result?.prediction === "PNEUMONIA";

  return (
    <main className="min-h-screen bg-[#080e19] text-slate-100">
      <div className="flex min-h-screen">

        {/* SIDEBAR */}
        <aside
          className={`fixed inset-y-0 left-0 z-50 w-64 border-r border-white/[0.07] bg-[#0b1322] transition-transform lg:static lg:translate-x-0 ${
            mobileMenu ? "translate-x-0" : "-translate-x-full"
          }`}
        >
          <div className="flex h-20 items-center justify-between border-b border-white/[0.07] px-6">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-400/10 text-cyan-400">
                <Activity size={24} />
              </div>

              <div>
                <h1 className="text-lg font-bold tracking-wide">
                  Pneumo<span className="text-cyan-400">Vision</span>
                </h1>
                <p className="text-[10px] uppercase tracking-[2px] text-slate-500">
                  Medical Intelligence
                </p>
              </div>
            </div>

            <button
              onClick={() => setMobileMenu(false)}
              className="text-slate-400 lg:hidden"
              aria-label="Close menu"
            >
              <X />
            </button>
          </div>

          <div className="px-4 py-7">
            <p className="mb-4 px-3 text-[10px] font-semibold uppercase tracking-[2px] text-slate-500">
              Workspace
            </p>

            <nav className="space-y-2">
              <a
                href="#overview"
                onClick={() => setMobileMenu(false)}
                className="flex items-center gap-3 rounded-xl bg-cyan-400/10 px-4 py-3 text-sm font-medium text-cyan-300"
              >
                <LayoutDashboard size={18} />
                Dashboard
              </a>

              <a
                href="#analyzer"
                onClick={() => setMobileMenu(false)}
                className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm text-slate-400 transition hover:bg-white/[0.05] hover:text-white"
              >
                <ScanLine size={18} />
                X-Ray Analyzer
              </a>

              <a
                href="/history"
                onClick={() => setMobileMenu(false)}
                className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm text-slate-400 transition hover:bg-white/[0.05] hover:text-white"
              >
                <Clock3 size={18} />
                History
              </a>

              <a
                href="#explainability"
                onClick={() => setMobileMenu(false)}
                className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm text-slate-400 transition hover:bg-white/[0.05] hover:text-white"
              >
                <BrainCircuit size={18} />
                Explainable AI
              </a>
            </nav>

            <p className="mb-4 mt-10 px-3 text-[10px] font-semibold uppercase tracking-[2px] text-slate-500">
              System
            </p>

            <div className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm text-slate-400">
              <BrainCircuit size={18} />
              AI Model: ResNet18
            </div>

            <div className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm text-slate-400">
              <Settings size={18} />
              Configuration
            </div>
          </div>

          <div className="absolute bottom-5 left-4 right-4 rounded-2xl border border-cyan-400/15 bg-cyan-400/[0.05] p-4">
            <div className="mb-2 flex items-center gap-2 text-cyan-300">
              <ShieldCheck size={17} />
              <span className="text-xs font-semibold">
                Research Prototype
              </span>
            </div>

            <p className="text-[11px] leading-5 text-slate-500">
              AI-assisted chest X-ray research and image classification.
              Not intended for clinical diagnosis.
            </p>
          </div>
        </aside>

        {mobileMenu && (
          <button
            className="fixed inset-0 z-40 bg-black/60 lg:hidden"
            onClick={() => setMobileMenu(false)}
            aria-label="Close navigation"
          />
        )}

        {/* MAIN CONTENT */}
        <section className="min-w-0 flex-1">

          {/* HEADER */}
          <header className="sticky top-0 z-30 flex h-20 items-center justify-between border-b border-white/[0.07] bg-[#080e19]/90 px-5 backdrop-blur-xl md:px-9">
            <div className="flex items-center gap-3">
              <button
                onClick={() => setMobileMenu(true)}
                className="text-slate-300 lg:hidden"
                aria-label="Open menu"
              >
                <Menu />
              </button>

              <div>
                <h2 className="text-lg font-semibold">Dashboard</h2>
                <p className="hidden text-xs text-slate-500 sm:block">
                  Chest X-Ray Intelligence Platform
                </p>
              </div>
            </div>

            <div className="flex items-center gap-3 md:gap-5">
              <div className="hidden items-center gap-2 rounded-xl border border-white/[0.08] bg-white/[0.03] px-3 py-2 text-xs text-slate-500 sm:flex">
                <Search size={15} />
                PneumoVision AI
              </div>

              <button
                className="relative text-slate-400"
                aria-label="Notifications"
              >
                <Bell size={20} />
                <span className="absolute -right-1 -top-1 h-2 w-2 rounded-full bg-cyan-400" />
              </button>

              <div className="flex h-9 w-9 items-center justify-center rounded-full border border-cyan-400/20 bg-cyan-400/10 text-sm font-bold text-cyan-300">
                PV
              </div>
            </div>
          </header>

          <div className="mx-auto max-w-[1500px] space-y-8 p-5 md:p-9">

            {/* WELCOME */}
            <section
              id="overview"
              className="flex flex-col justify-between gap-4 md:flex-row md:items-center"
            >
              <div>
                <p className="mb-2 text-xs font-semibold uppercase tracking-[2px] text-cyan-400">
                  AI Powered Radiology Research
                </p>

                <h2 className="text-3xl font-bold tracking-tight md:text-4xl">
                  Welcome to{" "}
                  <span className="text-cyan-400">PneumoVision</span>
                </h2>

                <p className="mt-2 text-sm text-slate-400">
                  Analyze chest X-ray images using deep learning technology.
                </p>
              </div>

              <a
                href="#analyzer"
                className="flex w-fit items-center gap-2 rounded-xl bg-cyan-400 px-5 py-3 text-sm font-bold text-[#07111c] transition hover:bg-cyan-300"
              >
                <ScanLine size={17} />
                New Analysis
                <ArrowUpRight size={16} />
              </a>
            </section>

            {/* STAT CARDS */}
            <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {[
                {
                  title: "AI Architecture",
                  value: "ResNet18",
                  detail: "ImageNet pretrained",
                  icon: BrainCircuit,
                },
                {
                  title: "Classification",
                  value: "2 Classes",
                  detail: "Normal / Pneumonia",
                  icon: HeartPulse,
                },
                {
                  title: "Input Modality",
                  value: "Chest X-Ray",
                  detail: "JPEG and PNG",
                  icon: FileImage,
                },
                {
                  title: "Analysis Mode",
                  value: "Research",
                  detail: "AI-assisted screening",
                  icon: Stethoscope,
                },
              ].map((item) => (
                <div
                  key={item.title}
                  className="rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5 transition hover:border-cyan-400/30"
                >
                  <div className="mb-5 flex items-center justify-between">
                    <p className="text-xs text-slate-400">{item.title}</p>

                    <div className="rounded-xl bg-cyan-400/10 p-2.5 text-cyan-400">
                      <item.icon size={19} />
                    </div>
                  </div>

                  <h3 className="text-2xl font-bold">{item.value}</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    {item.detail}
                  </p>
                </div>
              ))}
            </section>

            {/* ANALYZER */}
            <section
              id="analyzer"
              className="grid grid-cols-1 gap-6 xl:grid-cols-5"
            >

              {/* UPLOAD CARD */}
              <div className="rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5 md:p-7 xl:col-span-3">
                <div className="mb-6 flex items-center justify-between">
                  <div>
                    <h3 className="text-lg font-bold">X-Ray Analyzer</h3>
                    <p className="mt-1 text-xs text-slate-500">
                      Upload a chest X-ray to start analysis.
                    </p>
                  </div>

                  <div className="rounded-xl bg-cyan-400/10 p-3 text-cyan-400">
                    <ScanLine size={23} />
                  </div>
                </div>

                <input
                  ref={inputRef}
                  type="file"
                  accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                  className="hidden"
                  onChange={(e) => selectFile(e.target.files?.[0])}
                />

                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={handleDrop}
                  onClick={() => inputRef.current?.click()}
                  className={`flex min-h-[290px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-5 text-center transition ${
                    dragging
                      ? "border-cyan-300 bg-cyan-400/10"
                      : "border-slate-700 bg-[#0b1422] hover:border-cyan-400/60"
                  }`}
                >
                  {preview ? (
                    <div className="w-full">
                      <img
                        src={preview}
                        alt="Uploaded chest X-ray preview"
                        className="mx-auto max-h-64 max-w-full rounded-xl object-contain"
                      />

                      <p className="mt-4 break-all text-sm font-medium text-cyan-300">
                        {file?.name}
                      </p>

                      <p className="mt-1 text-xs text-slate-500">
                        Click to replace image
                      </p>
                    </div>
                  ) : (
                    <>
                      <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-cyan-400/10 text-cyan-400">
                        <UploadCloud size={32} />
                      </div>

                      <h4 className="text-base font-semibold">
                        Drag and drop your X-Ray
                      </h4>

                      <p className="mt-2 text-sm text-slate-500">
                        or click to browse files
                      </p>

                      <div className="mt-5 flex flex-wrap justify-center gap-2">
                        <span className="rounded-lg border border-white/10 px-3 py-1.5 text-[10px] text-slate-400">
                          JPG / JPEG
                        </span>

                        <span className="rounded-lg border border-white/10 px-3 py-1.5 text-[10px] text-slate-400">
                          PNG
                        </span>

                        <span className="rounded-lg border border-white/10 px-3 py-1.5 text-[10px] text-slate-400">
                          MAX 10 MB
                        </span>
                      </div>
                    </>
                  )}
                </div>

                {error && (
                  <div className="mt-4 flex items-start gap-2 rounded-xl border border-red-400/20 bg-red-400/10 p-3 text-sm text-red-300">
                    <AlertCircle size={18} className="shrink-0" />
                    {error}
                  </div>
                )}

                <div className="mt-5 flex flex-wrap gap-3">
                  <button
                    onClick={analyzeImage}
                    disabled={!file || loading}
                    className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-5 py-3.5 text-sm font-bold text-[#07111c] transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {loading ? (
                      <>
                        <Loader2 size={18} className="animate-spin" />
                        Analyzing...
                      </>
                    ) : (
                      <>
                        <BrainCircuit size={18} />
                        Analyze X-Ray
                      </>
                    )}
                  </button>

                  <button
                    onClick={resetAnalysis}
                    disabled={
                      loading ||
                      (!file &&
                        !result &&
                        !gradcamResult &&
                        !error &&
                        !gradcamError)
                    }
                    className="flex items-center justify-center gap-2 rounded-xl border border-white/10 px-5 py-3.5 text-sm text-slate-300 transition hover:bg-white/5 disabled:opacity-40"
                  >
                    <RefreshCw size={16} />
                    Reset
                  </button>
                </div>

                <p className="mt-4 text-center text-[10px] text-slate-500">
                  Supported images: JPG, JPEG and PNG · Maximum 10 MB
                </p>
              </div>

              {/* RESULT CARD */}
              <div
                id="history"
                className="rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5 md:p-7 xl:col-span-2"
              >
                <div className="mb-6 flex items-center justify-between">
                  <div>
                    <h3 className="text-lg font-bold">Analysis Results</h3>
                    <p className="mt-1 text-xs text-slate-500">
                      AI classification output
                    </p>
                  </div>

                  <div className="rounded-xl bg-emerald-400/10 p-3 text-emerald-400">
                    <Activity size={23} />
                  </div>
                </div>

                {loading ? (
                  <div className="flex min-h-[300px] flex-col items-center justify-center text-center">
                    <Loader2
                      size={42}
                      className="animate-spin text-cyan-400"
                    />
                    <p className="mt-5 font-semibold">Analyzing X-Ray</p>
                    <p className="mt-2 text-xs text-slate-500">
                      Running ResNet18 inference and Grad-CAM...
                    </p>
                  </div>
                ) : result ? (
                  <div className="space-y-6">
                    <div
                      className={`rounded-2xl border p-5 ${
                        isPneumonia
                          ? "border-amber-400/20 bg-amber-400/[0.06]"
                          : "border-emerald-400/20 bg-emerald-400/[0.06]"
                      }`}
                    >
                      <p className="text-xs text-slate-400">
                        Predicted class
                      </p>

                      <h4
                        className={`mt-2 text-2xl font-bold ${
                          isPneumonia
                            ? "text-amber-300"
                            : "text-emerald-300"
                        }`}
                      >
                        {result.prediction}
                      </h4>

                      <p className="mt-2 text-xs text-slate-500">
                        Model confidence
                      </p>

                      <p className="mt-1 text-4xl font-bold">
                        {result.confidence.toFixed(2)}%
                      </p>
                    </div>

                    <div>
                      <h4 className="mb-4 text-sm font-semibold">
                        Class probabilities
                      </h4>

                      {(["NORMAL", "PNEUMONIA"] as const).map((name) => (
                        <div key={name} className="mb-5">
                          <div className="mb-2 flex justify-between text-xs">
                            <span className="text-slate-400">{name}</span>

                            <span className="font-semibold">
                              {result.probabilities[name].toFixed(2)}%
                            </span>
                          </div>

                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div
                              className={`h-full rounded-full transition-all duration-700 ${
                                name === "PNEUMONIA"
                                  ? "bg-amber-400"
                                  : "bg-emerald-400"
                              }`}
                              style={{
                                width: `${result.probabilities[name]}%`,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    <div className="flex items-start gap-2 rounded-xl bg-white/[0.03] p-3 text-xs text-slate-400">
                      <CheckCircle2
                        size={16}
                        className="shrink-0 text-emerald-400"
                      />
                      Prediction received successfully.
                    </div>

                    <p className="break-all text-[11px] text-slate-500">
                      File: {result.filename}
                    </p>

                    <p className="text-[10px] leading-5 text-slate-500">
                      {result.notice}
                    </p>
                  </div>
                ) : (
                  <div className="flex min-h-[300px] flex-col items-center justify-center text-center">
                    <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-white/[0.04] text-slate-500">
                      <FileImage size={30} />
                    </div>

                    <h4 className="font-semibold text-slate-300">
                      No analysis yet
                    </h4>

                    <p className="mt-2 max-w-[220px] text-xs leading-6 text-slate-500">
                      Upload a chest X-ray and click Analyze to view AI results.
                    </p>
                  </div>
                )}
              </div>
            </section>

            {/* EXPLAINABLE AI INFORMATION */}
            <section id="explainability" className="space-y-5">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[2px] text-cyan-400">
                  Understanding Artificial Intelligence
                </p>
                <h3 className="mt-2 text-2xl font-bold">
                  Explainable AI (XAI)
                </h3>
                <p className="mt-2 text-sm text-slate-400">
                  Understand how PneumoVision AI processes chest X-ray images
                  and generates its predictions.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
                <div className="rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5">
                  <div className="mb-4 text-cyan-400">
                    <BrainCircuit size={28} />
                  </div>
                  <h4 className="font-bold">ResNet18 Architecture</h4>
                  <p className="mt-3 text-sm leading-6 text-slate-400">
                    ResNet18 is a convolutional neural network that extracts
                    visual features from X-ray images and classifies them into
                    Normal or Pneumonia categories.
                  </p>
                </div>

                <div className="rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5">
                  <div className="mb-4 text-purple-400">
                    <ScanLine size={28} />
                  </div>
                  <h4 className="font-bold">Grad-CAM Technology</h4>
                  <p className="mt-3 text-sm leading-6 text-slate-400">
                    Grad-CAM uses gradients to generate a heatmap highlighting
                    image regions associated with the model's prediction.
                  </p>
                </div>

                <div className="rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5">
                  <div className="mb-4 text-emerald-400">
                    <Activity size={28} />
                  </div>
                  <h4 className="font-bold">Prediction Confidence</h4>
                  <p className="mt-3 text-sm leading-6 text-slate-400">
                    The confidence score represents the model's estimated
                    probability for its predicted class. It does not guarantee
                    diagnostic accuracy.
                  </p>
                </div>
              </div>

              <div className="rounded-2xl border border-white/[0.07] bg-[#101a2a] p-6">
                <h4 className="mb-5 text-lg font-bold">
                  How PneumoVision AI Works
                </h4>

                <div className="grid grid-cols-1 gap-3 text-center sm:grid-cols-4">
                  {[
                    "X-Ray Upload",
                    "ResNet18 Processing",
                    "AI Classification",
                    "Grad-CAM Visualization",
                  ].map((step, index) => (
                    <div key={step} className="rounded-xl bg-[#080e19] p-5">
                      <div className="mx-auto mb-3 flex h-9 w-9 items-center justify-center rounded-full bg-cyan-400/10 font-bold text-cyan-400">
                        {index + 1}
                      </div>
                      <p className="text-sm font-semibold">{step}</p>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-2xl border border-amber-400/20 bg-amber-400/[0.05] p-5">
                <h4 className="font-bold text-amber-300">
                  Important Information
                </h4>
                <p className="mt-2 text-sm leading-6 text-slate-400">
                  Grad-CAM highlights regions associated with model activation.
                  These highlights are not confirmed signs of infection.
                  PneumoVision AI is a research prototype and is not intended
                  for clinical diagnosis.
                </p>
              </div>
            </section>

            {/* GRAD-CAM VISUALIZATION */}
            {gradcamResult && (
              <section
                id="gradcam-visualization"
                className="space-y-5"
              >
                <div>
                  <p className="text-xs font-semibold uppercase tracking-[2px] text-cyan-400">
                    Explainable AI
                  </p>

                  <h3 className="mt-2 text-2xl font-bold">
                    Grad-CAM Visualization
                  </h3>

                  <p className="mt-2 text-sm text-slate-400">
                    Visual representations of regions associated with model activation.
                  </p>
                </div>

                <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
                  {[
                    {
                      title: "Original X-Ray",
                      src: preview,
                      detail: "Original uploaded chest X-ray",
                    },
                    {
                      title: "Grad-CAM Heatmap",
                      src: `data:image/png;base64,${gradcamResult.heatmap}`,
                      detail: "Model activation heatmap",
                    },
                    {
                      title: "X-Ray + Grad-CAM",
                      src: `data:image/png;base64,${gradcamResult.overlay}`,
                      detail: "Combined X-ray and activation overlay",
                    },
                  ].map((item) => (
                    <article
                      key={item.title}
                      className="rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5"
                    >
                      <h4 className="mb-4 font-semibold">
                        {item.title}
                      </h4>

                      <div className="flex min-h-[220px] items-center justify-center rounded-xl bg-[#080e19] p-2">
                        <img
                          src={item.src}
                          alt={item.title}
                          className="max-h-72 w-full rounded-lg object-contain"
                        />
                      </div>

                      <p className="mt-3 text-xs text-slate-500">
                        {item.detail}
                      </p>
                    </article>
                  ))}
                </div>

                <div className="rounded-xl border border-cyan-400/10 bg-cyan-400/[0.05] p-4">
                  <div className="flex items-center gap-2 text-cyan-300">
                    <Activity size={18} />
                    <span className="text-sm font-semibold">
                      Grad-CAM generated successfully
                    </span>
                  </div>

                  <p className="mt-2 text-xs leading-5 text-slate-400">
                    Grad-CAM highlights image regions associated with the
                    model's activation. It does not establish a clinical
                    finding or diagnosis.
                  </p>
                </div>
              </section>
            )}

            {gradcamError && (
              <div className="rounded-xl border border-amber-400/20 bg-amber-400/10 p-4 text-sm text-amber-300">
                Grad-CAM unavailable: {gradcamError}
              </div>
            )}

            {/* MODEL INFORMATION */}
            <section className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="flex items-center gap-4 rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5">
                <div className="rounded-xl bg-cyan-400/10 p-3 text-cyan-400">
                  <BrainCircuit size={24} />
                </div>

                <div>
                  <h4 className="text-sm font-semibold">
                    ResNet18 Architecture
                  </h4>

                  <p className="mt-1 text-xs text-slate-500">
                    Transfer learning · ImageNet pretrained
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-4 rounded-2xl border border-white/[0.07] bg-[#101a2a] p-5">
                <div className="rounded-xl bg-emerald-400/10 p-3 text-emerald-400">
                  <ShieldCheck size={24} />
                </div>

                <div>
                  <h4 className="text-sm font-semibold">
                    Research Environment
                  </h4>

                  <p className="mt-1 text-xs text-slate-500">
                    AI-assisted image classification prototype
                  </p>
                </div>
              </div>
            </section>

            {/* FOOTER */}
            <footer className="border-t border-white/[0.07] pt-6 text-center">
              <p className="text-xs text-slate-500">
                © 2026 PneumoVision AI · Chest X-Ray Research Platform
              </p>

              <p className="mt-2 text-[10px] text-slate-600">
                For research and educational purposes only. Not a substitute
                for professional medical diagnosis.
              </p>
            </footer>
          </div>
        </section>
      </div>
    </main>
  );
}
