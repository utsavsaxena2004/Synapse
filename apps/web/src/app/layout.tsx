import type { Metadata } from "next";
import type { ReactNode } from "react";

import "./globals.css";

export const metadata: Metadata = {
  title: "Synapse 2.0 — Autonomous Multi-Agent Scientific Research Engine",
  description:
    "Live LangGraph + MCP + Hybrid RAG scientific discovery workbench with HITL review and deterministic citation verification.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}