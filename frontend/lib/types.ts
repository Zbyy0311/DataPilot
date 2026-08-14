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
}

export interface AnalyzeResponse {
  question: string;
  dataset_id: string;
  profile: string;
  plan: string;
  analysis: string;
  review: "PASS" | "REVISE";
  review_reason: string;
  final_report: string;
  tool_calls: ToolCallRecord[];
  chart_options: Record<string, unknown>[];
  table: { columns: string[]; rows: Record<string, unknown>[] } | null;
}

/** Live events emitted by the /api/analyze/stream endpoint. */
export type StreamEvent =
  | { type: "tool_call"; tool: string; args: Record<string, unknown>; status: "success" | "error"; result: unknown }
  | { type: "review"; review: string; reason: string }
  | { type: "done"; payload: AnalyzeResponse }
  | { type: "error"; message: string };
