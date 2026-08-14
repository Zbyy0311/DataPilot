import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "DataPilot — 数据分析 Agent",
  description: "上传 CSV/XLSX，用自然语言提问，LangGraph Agent 自主完成数据分析",
};

export default function RootLayout({
  children,
}: {
  children: ReactNode;
}) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
