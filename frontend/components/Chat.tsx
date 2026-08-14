"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import Markdown from "./Markdown";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

interface ChatProps {
  messages: ChatMessage[];
  onSend: (question: string) => void;
  disabled?: boolean;
  noDataset?: boolean;
  thinking?: boolean;
}

const SAMPLE_QUESTIONS = [
  "各区域的总收入对比，画个柱状图",
  "哪个品类最畅销？用数据说明",
  "按月分析收入趋势",
];

export default function Chat({ messages, onSend, disabled, noDataset, thinking }: ChatProps) {
  const [input, setInput] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, thinking]);

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    const question = input.trim();
    if (!question || disabled) return;
    onSend(question);
    setInput("");
  };

  return (
    <div className="chat-root">
      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 && !thinking && (
          <div className="empty-state">
            <strong>向你的数据提问</strong>
            <span>
              {noDataset
                ? "先上传一个数据集，然后可以用自然语言提问。"
                : "可以直接输入问题，或点击下面的示例："}
            </span>
            {!noDataset && (
              <div className="sample-chips">
                {SAMPLE_QUESTIONS.map((question) => (
                  <button
                    key={question}
                    type="button"
                    className="sample-chip"
                    disabled={disabled}
                    onClick={() => onSend(question)}
                  >
                    {question}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        {messages.map((message, index) => (
          <div key={index} className={`message-row ${message.role}`}>
            <span className={`avatar ${message.role}`}>
              {message.role === "user" ? "我" : "AI"}
            </span>
            <div className={`bubble ${message.role === "assistant" ? "markdown" : ""}`}>
              {message.role === "assistant" ? (
                <Markdown text={message.content} />
              ) : (
                message.content
              )}
            </div>
          </div>
        ))}
        {thinking && (
          <div className="message-row assistant">
            <span className="avatar assistant">AI</span>
            <div className="bubble thinking">
              <span className="dot-pulse" />
              <span className="dot-pulse" />
              <span className="dot-pulse" />
            </div>
          </div>
        )}
      </div>
      <form onSubmit={handleSubmit} className="chat-input-row">
        <input
          type="text"
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder={noDataset ? "请先上传数据集…" : "输入你的问题…"}
          disabled={disabled}
        />
        <button type="submit" disabled={disabled || !input.trim()}>
          发送
        </button>
      </form>
      <div className="chat-hint">Enter 发送 · 分析过程约 30–90 秒，右侧时间线实时可见</div>
    </div>
  );
}
