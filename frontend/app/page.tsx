"use client";

import { useEffect, useRef, useState } from "react";
import Chat from "@/components/Chat";
import Chart from "@/components/Chart";
import DataTable from "@/components/DataTable";
import DatasetPreview from "@/components/DatasetPreview";
import FinalReport from "@/components/FinalReport";
import ToolTimeline from "@/components/ToolTimeline";
import UploadZone from "@/components/UploadZone";
import { analyzeStream, checkHealth, uploadDataset } from "@/lib/api";
import type {
  AnalyzeResponse,
  DatasetPreview as DatasetPreviewType,
  ToolCallRecord,
} from "@/lib/types";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

type ResultTab = "timeline" | "report" | "charts" | "data";

const TAB_LABELS: Record<ResultTab, string> = {
  timeline: "工具时间线",
  report: "最终报告",
  charts: "图表",
  data: "查询结果",
};

export default function Home() {
  const [preview, setPreview] = useState<DatasetPreviewType | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [backendOk, setBackendOk] = useState<boolean | null>(null);
  const [activeTab, setActiveTab] = useState<ResultTab>("timeline");

  // Live streaming state.
  const [streaming, setStreaming] = useState(false);
  const [liveToolCalls, setLiveToolCalls] = useState<ToolCallRecord[]>([]);
  const [liveStatus, setLiveStatus] = useState("");
  const [elapsed, setElapsed] = useState(0);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      const ok = await checkHealth();
      if (!cancelled) setBackendOk(ok);
    };
    poll();
    const interval = setInterval(poll, 15000);
    return () => {
      cancelled = true;
      clearInterval(interval);
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, []);

  const handleUpload = async (file: File) => {
    setUploading(true);
    setError("");
    try {
      const uploaded = await uploadDataset(file);
      setPreview(uploaded);
      setResult(null);
      setMessages([]);
      setLiveToolCalls([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleSend = async (question: string) => {
    if (!preview || streaming) return;
    setMessages((prev) => [...prev, { role: "user", content: question }]);
    setError("");
    setResult(null);
    setLiveToolCalls([]);
    setStreaming(true);
    setActiveTab("timeline");
    setElapsed(0);
    timerRef.current = setInterval(() => {
      setElapsed((s) => s + 1);
    }, 1000);
    try {
      const analysis = await analyzeStream(
        question,
        preview.dataset_id,
        (event) => {
          if (event.type === "tool_call") {
            setLiveToolCalls((prev) => [
              ...prev,
              {
                tool: event.tool,
                args: event.args,
                status: event.status,
                result: event.result,
                call_id: event.call_id,
                sequence: event.sequence,
                duration_ms: event.duration_ms,
                error: event.error,
              },
            ]);
            setLiveStatus(`${event.tool} · ${event.status === "success" ? "成功" : "失败"}`);
          } else if (event.type === "review") {
            setLiveStatus(`reviewer · ${event.review}`);
          }
        }
      );
      setResult(analysis);
      setActiveTab("report");
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: analysis.final_report },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setStreaming(false);
      setLiveStatus("");
      if (timerRef.current) clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const displayedToolCalls = streaming
    ? liveToolCalls
    : result?.tool_calls ?? liveToolCalls;

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none">
              <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="1.8" />
              <path
                d="m15.5 8.5-2 5-5 2 2-5z"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <div>
            <div className="brand-name">DataPilot</div>
            <div className="brand-tag">自然语言数据分析 Agent</div>
          </div>
        </div>
        <div
          className={`health ${backendOk === null ? "" : backendOk ? "ok" : "down"}`}
          title={backendOk ? "Backend reachable" : "Backend unreachable"}
        >
          <span className="health-dot" />
          {backendOk === null ? "检测后端…" : backendOk ? "后端已连接" : "后端未连接"}
        </div>
      </header>

      <main className="app-main">
        {error && (
          <div className="error-banner" role="alert">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true" style={{ flex: "none", marginTop: 2 }}>
              <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="1.8" />
              <path d="M12 8v5m0 3h.01" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
            <span>{error}</span>
          </div>
        )}

        <div className="app-grid">
          <aside className="sidebar">
            <section className="panel">
              <h2 className="panel-title">
                数据集
                {preview && <span className="panel-meta">{preview.name}</span>}
              </h2>
              <UploadZone onUpload={handleUpload} busy={uploading} disabled={streaming} />
              {preview ? (
                <DatasetPreview preview={preview} />
              ) : (
                <p className="table-caption" style={{ marginTop: 10 }}>
                  上传 CSV/XLSX 文件后，这里会显示结构与数据预览。
                </p>
              )}
            </section>

            <section className="panel chat-panel">
              <h2 className="panel-title">对话</h2>
              <Chat
                messages={messages}
                onSend={handleSend}
                disabled={streaming || !preview}
                noDataset={!preview}
                thinking={streaming}
              />
            </section>
          </aside>

          <section className="panel results-panel">
            <div className="tab-bar" role="tablist">
              {(Object.keys(TAB_LABELS) as ResultTab[]).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === tab}
                  className={`tab ${activeTab === tab ? "active" : ""}`}
                  onClick={() => setActiveTab(tab)}
                >
                  {TAB_LABELS[tab]}
                  {tab === "timeline" && displayedToolCalls.length > 0 && (
                    <span className="tab-badge">{displayedToolCalls.length}</span>
                  )}
                  {tab === "charts" && result && result.chart_options.length > 0 && (
                    <span className="tab-badge">{result.chart_options.length}</span>
                  )}
                  {tab === "data" && result?.table && (
                    <span className="tab-badge">{result.table.rows.length}</span>
                  )}
                </button>
              ))}
              {streaming && (
                <span className="panel-meta" style={{ marginLeft: "auto", alignSelf: "center" }}>
                  分析中 · {elapsed}s
                </span>
              )}
            </div>

            <div className="tab-content" role="tabpanel">
              {activeTab === "timeline" && (
                <>
                  {streaming && (
                    <div className="status-banner" style={{ marginBottom: 12 }}>
                      <span className="spinner" aria-hidden="true" />
                      <span>Agent 正在分析{liveStatus ? ` · ${liveStatus}` : ""}…</span>
                    </div>
                  )}
                  <ToolTimeline toolCalls={displayedToolCalls} />
                </>
              )}

              {activeTab === "report" && (
                <FinalReport
                  report={result?.final_report ?? ""}
                  review={result?.review ?? "REVIEW_ERROR"}
                  reviewReason={result?.review_reason ?? ""}
                />
              )}

              {activeTab === "charts" &&
                (result && result.chart_options.length > 0 ? (
                  <div className="stack">
                    {result.chart_options.map((option, index) => {
                      const chartOption =
                        (option as { option?: Record<string, unknown> }).option ?? option;
                      return (
                        <Chart key={index} option={chartOption as Record<string, unknown>} />
                      );
                    })}
                  </div>
                ) : (
                  <div className="empty-state">
                    <strong>暂无图表</strong>
                    <span>分析中生成了图表后会显示在这里。</span>
                  </div>
                ))}

              {activeTab === "data" &&
                (result?.table ? (
                  <DataTable columns={result.table.columns} rows={result.table.rows} />
                ) : (
                  <div className="empty-state">
                    <strong>暂无查询结果</strong>
                    <span>Agent 执行 SQL 查询后，结果表会显示在这里。</span>
                  </div>
                ))}
            </div>
          </section>
        </div>
      </main>
    </>
  );
}
