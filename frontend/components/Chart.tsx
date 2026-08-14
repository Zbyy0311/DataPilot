"use client";

import { useEffect, useRef, useState } from "react";
import type { EChartsOption } from "echarts";

interface ChartProps {
  option: Record<string, unknown>;
  height?: number;
}

export default function Chart({ option, height = 360 }: ChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let cleanup: (() => void) | undefined;
    setReady(false);

    import("echarts").then((echarts) => {
      if (cancelled || !containerRef.current) return;
      // NOTE: the container must be visible (measurable) when echarts.init
      // runs — a display:none element reports width 0 and the chart comes
      // out collapsed. We hide it with `visibility` instead, and a
      // ResizeObserver keeps the chart fitted on tab switches / resizes.
      const chart = echarts.init(containerRef.current);
      chart.setOption(option as EChartsOption);
      setReady(true);
      const observer = new ResizeObserver(() => chart.resize());
      observer.observe(containerRef.current);
      cleanup = () => {
        observer.disconnect();
        chart.dispose();
      };
    });

    return () => {
      cancelled = true;
      cleanup?.();
    };
  }, [option]);

  return (
    <div style={{ position: "relative", height }}>
      {!ready && (
        <div className="skeleton" style={{ position: "absolute", inset: 0 }} aria-hidden="true" />
      )}
      <div
        ref={containerRef}
        style={{
          width: "100%",
          height: "100%",
          visibility: ready ? "visible" : "hidden",
        }}
      />
    </div>
  );
}
