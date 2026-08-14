"use client";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <html lang="zh">
      <body style={{ padding: 24, fontFamily: "sans-serif" }}>
        <h1>应用出错了</h1>
        <p style={{ color: "#b91c1c", whiteSpace: "pre-wrap" }}>
          {error.message || "发生未知错误"}
        </p>
        <button onClick={reset}>重试</button>
      </body>
    </html>
  );
}
