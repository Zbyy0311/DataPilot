export interface ColumnInfo {
  name: string;
  dtype: string;
  missing: number;
  unique?: number | null;
}

export interface DatasetPreview {
  dataset_id: string;
  name: string;
  row_count: number;
  column_count: number;
  columns: ColumnInfo[];
  rows: Record<string, unknown>[];
}

export interface ToolCallRecord {
  tool: string;
  args: Record<string, unknown>;
  status: "success" | "error";
  result: unknown;
  /** Tool call id from the LLM message (V1.1 trace metadata). */
  call_id: string;
  /** 1-based execution order within the run (V1.1 trace metadata). */
  sequence: number;
  /** Execution time in milliseconds (V1.1 trace metadata). */
  duration_ms: number;
  /** Error message when status is "error" (V1.1 trace metadata). */
  error: string | null;
}

export interface AnalyzeResponse {
  question: string;
  dataset_id: string;
  thread_id: string;
  profile: string;
  plan: string;
  analysis: string;
  review: "PASS" | "REVISE" | "REVIEW_ERROR";
  review_reason: string;
  final_report: string;
  tool_calls: ToolCallRecord[];
  chart_options: Record<string, unknown>[];
  table: { columns: string[]; rows: Record<string, unknown>[] } | null;
}

/** Live events emitted by the /api/analyze/stream endpoint. */
export type StreamEvent =
  | {
      type: "tool_call";
      tool: string;
      args: Record<string, unknown>;
      status: "success" | "error";
      result: unknown;
      call_id: string;
      sequence: number;
      duration_ms: number;
      error: string | null;
    }
  | { type: "review"; review: string; reason: string }
  | { type: "done"; payload: AnalyzeResponse }
  | { type: "error"; message: string };
