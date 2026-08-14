"use client";

import { ChangeEvent, DragEvent, useRef, useState } from "react";

interface UploadZoneProps {
  onUpload: (file: File) => void;
  disabled?: boolean;
  busy?: boolean;
}

export default function UploadZone({ onUpload, disabled, busy }: UploadZoneProps) {
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFiles = (files: FileList | null) => {
    const file = files?.[0];
    if (!file || disabled || busy) return;
    onUpload(file);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    handleFiles(event.dataTransfer.files);
  };

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    handleFiles(event.target.files);
    event.target.value = "";
  };

  const classes = [
    "dropzone",
    dragActive ? "drag-active" : "",
    busy ? "busy" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <>
      <div
        className={classes}
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-label="上传数据集文件"
        onClick={() => {
          if (!disabled && !busy) inputRef.current?.click();
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !disabled && !busy) inputRef.current?.click();
        }}
        onDragOver={(event) => {
          event.preventDefault();
          if (!disabled && !busy) setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
      >
        {busy ? (
          <>
            <span className="spinner" aria-hidden="true" />
            <span className="dropzone-title">正在上传…</span>
          </>
        ) : (
          <>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M12 16V4m0 0 4 4m-4-4L8 8"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <path
                d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
            <span className="dropzone-title">拖拽文件到此处，或点击选择</span>
            <span className="dropzone-hint">支持 .csv / .xlsx / .xls</span>
          </>
        )}
      </div>
      <input
        ref={inputRef}
        type="file"
        accept=".csv,.xlsx,.xls"
        style={{ display: "none" }}
        onChange={handleChange}
        disabled={disabled || busy}
      />
    </>
  );
}
