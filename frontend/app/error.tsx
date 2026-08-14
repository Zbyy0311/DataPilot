"use client";

export default function Error({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div style={{ padding: 24, maxWidth: 720, margin: "0 auto" }}>
      <h1>页面出错了</h1>
      <p style={{ color: "#b91c1c", whiteSpace: "pre-wrap" }}>
        {error.message || "发生未知错误"}
      </p>
      <button onClick={reset}>重试</button>
    </div>
  );
}
