import type {
  AnalyzeResponse,
  DatasetPreview,
  StreamEvent,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

async function handle<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.text();
    throw new Error(body || `Request failed with status ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function uploadDataset(file: File): Promise<DatasetPreview> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${API_BASE}/api/datasets/upload`, {
    method: "POST",
    body: form,
  });
  return handle<DatasetPreview>(response);
}

/** True when the backend health endpoint responds. */
export async function checkHealth(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE}/api/health`);
    return response.ok;
  } catch {
    return false;
  }
}

export async function analyze(
  question: string,
  datasetId: string
): Promise<AnalyzeResponse> {
  const response = await fetch(`${API_BASE}/api/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, dataset_id: datasetId }),
  });
  return handle<AnalyzeResponse>(response);
}

/**
 * Run an analysis and receive Server-Sent Events: tool_call / review / done / error.
 * Resolves with the final AnalyzeResponse (from the "done" event).
 */
export async function analyzeStream(
  question: string,
  datasetId: string,
  onEvent: (event: StreamEvent) => void
): Promise<AnalyzeResponse> {
  const response = await fetch(`${API_BASE}/api/analyze/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({ question, dataset_id: datasetId }),
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(body || `Request failed with status ${response.status}`);
  }
  if (!response.body) {
    throw new Error("Streaming not supported by this browser");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let donePayload: AnalyzeResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE frames are separated by a blank line.
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of frame.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const event = JSON.parse(line.slice(6)) as StreamEvent;
        if (event.type === "done") {
          donePayload = event.payload;
        } else if (event.type === "error") {
          throw new Error(event.message);
        } else {
          onEvent(event);
        }
      }
      boundary = buffer.indexOf("\n\n");
    }
  }

  if (!donePayload) {
    throw new Error("Analysis finished without a final payload");
  }
  return donePayload;
}
