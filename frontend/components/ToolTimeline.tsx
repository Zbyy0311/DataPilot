import type { ToolCallRecord } from "@/lib/types";

interface ToolTimelineProps {
  toolCalls: ToolCallRecord[];
}

const TOOL_LABELS: Record<string, string> = {
  inspect_dataset: "查看数据结构",
  query_dataset: "SQL 查询",
  calculate_statistics: "统计计算",
  get_dimension_values: "维度取值",
  create_chart: "生成图表",
};

function formatDuration(durationMs: number): string {
  if (!durationMs) return "<1ms";
  if (durationMs < 1000) return `${durationMs}ms`;
  return `${(durationMs / 1000).toFixed(2)}s`;
}

export default function ToolTimeline({ toolCalls }: ToolTimelineProps) {
  if (toolCalls.length === 0) {
    return (
      <div className="empty-state">
        <strong>还没有工具调用</strong>
        <span>提问后，这里会实时显示 Agent 调用的每个工具及其参数和结果。</span>
      </div>
    );
  }
  return (
    <ol className="timeline">
      {toolCalls.map((call, index) => (
        <li
          key={`${call.call_id || call.tool}-${index}`}
          className={`timeline-item ${call.status}`}
          style={{ animationDelay: `${Math.min(index * 60, 300)}ms` }}
        >
          <span className="timeline-marker" aria-hidden="true">
            {call.sequence || index + 1}
          </span>
          <div>
            <div className="timeline-head">
              <span className="timeline-title">{TOOL_LABELS[call.tool] ?? call.tool}</span>
              <span className="timeline-tool mono">{call.tool}</span>
              <span className={`badge ${call.status}`}>
                {call.status === "success" ? "成功" : "失败"}
              </span>
              <span className="timeline-meta mono">
                #{call.sequence ?? index + 1} · {formatDuration(call.duration_ms)}
              </span>
            </div>
            {call.error && (
              <div className="timeline-error" role="alert">
                {call.error}
              </div>
            )}
            <details className="timeline-details">
              <summary>args</summary>
              <pre className="mono pre-block">{JSON.stringify(call.args, null, 2)}</pre>
            </details>
            <details className="timeline-details">
              <summary>result</summary>
              <pre className="mono pre-block">{JSON.stringify(call.result, null, 2)}</pre>
            </details>
          </div>
        </li>
      ))}
    </ol>
  );
}
