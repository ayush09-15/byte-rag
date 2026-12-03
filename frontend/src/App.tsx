import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";

import { fetchHealth, runInvestigation } from "./api/byteApi";
import { CitationModal } from "./components/CitationModal";
import { InvestigationCard } from "./components/InvestigationCard";
import type {
  CitationDetail,
  ConversationMessage,
  HealthResponse,
  SelectedCitation,
} from "./types/investigation";

const EXAMPLE_QUESTIONS = [
  "Why did AetherStream (CR-208) receive payout PAY-8801 despite pending KYC?",
  "What happened with the publicly exposed S3 bucket, what data was downloaded, and how was it remediated?",
  "Inspect gifting events for CR-208 and payment gateway status for TXN-00001.",
];

type HealthState =
  | { kind: "loading" }
  | { kind: "healthy"; data: HealthResponse }
  | { kind: "error"; message: string };

export default function App() {
  const [health, setHealth] = useState<HealthState>({ kind: "loading" });
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [selectedCitation, setSelectedCitation] = useState<SelectedCitation | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const checkHealth = useCallback(async () => {
    setHealth({ kind: "loading" });
    try {
      const data = await fetchHealth();
      setHealth({ kind: "healthy", data });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Backend unreachable";
      setHealth({ kind: "error", message });
    }
  }, []);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  const submitQuestion = useCallback(
    async (rawQuestion: string) => {
      const trimmed = rawQuestion.trim();
      if (!trimmed || isLoading) return;

      const userId = `${Date.now()}-user`;
      const timestamp = new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      });

      setMessages((prev) => [
        ...prev,
        { id: userId, role: "user", question: trimmed, timestamp },
      ]);
      setInput("");
      setIsLoading(true);

      try {
        const result = await runInvestigation(trimmed);
        setMessages((prev) => [
          ...prev,
          {
            id: `${Date.now()}-assistant`,
            role: "assistant",
            question: trimmed,
            timestamp: new Date().toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
            }),
            result,
          },
        ]);
      } catch (err) {
        const errorMessage =
          err instanceof Error ? err.message : "Unable to complete investigation.";
        setMessages((prev) => [
          ...prev,
          {
            id: `${Date.now()}-error`,
            role: "error",
            question: trimmed,
            timestamp: new Date().toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
            }),
            errorMessage,
          },
        ]);
      } finally {
        setIsLoading(false);
      }
    },
    [isLoading],
  );

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void submitQuestion(input);
  };

  const handleClear = () => {
    if (isLoading) return;
    setMessages([]);
    setSelectedCitation(null);
  };

  const handleInspectCitation = (citation: string, detail: CitationDetail | null) => {
    setSelectedCitation({ citation, detail });
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
        <div className="mx-auto max-w-5xl px-4 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-indigo-500/40 bg-indigo-500/15 font-mono text-sm font-bold text-indigo-300">
              B
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-white">BYTE</h1>
                <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-[10px] font-medium text-indigo-300">
                  RAG-Quest 2026
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Multi-Source Enterprise Investigation Chatbot (MWI)
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {health.kind === "loading" && (
              <span className="rounded-full border border-slate-800 bg-slate-900 px-2.5 py-1 text-xs text-slate-400">
                API: checking...
              </span>
            )}
            {health.kind === "healthy" && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-300">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                API Online ({health.data.version})
              </span>
            )}
            {health.kind === "error" && (
              <button
                type="button"
                onClick={() => void checkHealth()}
                className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/35 bg-rose-500/10 px-2.5 py-1 text-xs font-medium text-rose-300 hover:bg-rose-500/20 cursor-pointer"
                title="Retry backend health check"
              >
                <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />
                API Offline — Retry
              </button>
            )}

            {messages.length > 0 && (
              <button
                type="button"
                onClick={handleClear}
                disabled={isLoading}
                className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50 cursor-pointer"
              >
                Clear Conversation
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Conversation Area */}
      <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-6 flex flex-col gap-6">
        {messages.length === 0 ? (
          <section className="my-auto rounded-2xl border border-slate-800 bg-slate-900/55 p-6 sm:p-8 space-y-6">
            <div className="space-y-2">
              <h2 className="text-xl font-semibold text-white">
                Start an MWI Enterprise Investigation
              </h2>
              <p className="text-sm text-slate-400 max-w-2xl leading-relaxed">
                Ask investigative questions across SQLite records, corporate PDF/DOCX policies,
                emails, Slack channels, JSONL audit logs, and CSV event logs. Every factual claim
                is grounded in clickable source citations.
              </p>
            </div>

            <div className="space-y-2.5">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Example Investigation Questions
              </div>
              <div className="grid grid-cols-1 gap-2.5">
                {EXAMPLE_QUESTIONS.map((example) => (
                  <button
                    key={example}
                    type="button"
                    disabled={isLoading}
                    onClick={() => void submitQuestion(example)}
                    className="text-left rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-3 text-sm text-slate-200 hover:border-indigo-500/45 hover:bg-slate-900 transition-colors cursor-pointer disabled:opacity-50"
                  >
                    {example}
                  </button>
                ))}
              </div>
            </div>
          </section>
        ) : (
          <div className="space-y-6">
            {messages.map((msg) => {
              if (msg.role === "user") {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-2xl rounded-2xl rounded-tr-xs border border-indigo-500/35 bg-indigo-600/20 px-4 py-3 text-sm text-white shadow-sm">
                      <div className="mb-1 flex items-center justify-between gap-4 text-[11px] text-indigo-200/80">
                        <span className="font-semibold">Investigator</span>
                        <span>{msg.timestamp}</span>
                      </div>
                      <p className="leading-relaxed">{msg.question}</p>
                    </div>
                  </div>
                );
              }

              if (msg.role === "error") {
                return (
                  <div
                    key={msg.id}
                    className="rounded-2xl border border-rose-500/40 bg-rose-950/35 p-4 text-sm text-rose-200 space-y-2"
                  >
                    <div className="flex items-center justify-between text-xs text-rose-300">
                      <span className="font-semibold uppercase tracking-wider">
                        Investigation API Error
                      </span>
                      <span>{msg.timestamp}</span>
                    </div>
                    <p>{msg.errorMessage}</p>
                  </div>
                );
              }

              if (!msg.result) return null;

              return (
                <div key={msg.id} className="space-y-1.5">
                  <div className="flex items-center gap-2 px-1 text-[11px] text-slate-400">
                    <span className="font-semibold text-indigo-300">BYTE</span>
                    <span>•</span>
                    <span>{msg.timestamp}</span>
                  </div>
                  <InvestigationCard
                    result={msg.result}
                    onInspectCitation={handleInspectCitation}
                  />
                </div>
              );
            })}
          </div>
        )}

        {isLoading && (
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 flex items-center gap-3 text-sm text-slate-300">
            <span className="h-4 w-4 rounded-full border-2 border-indigo-400 border-t-transparent animate-spin shrink-0" />
            <span>
              Running multi-source retrieval across SQL, logs, CSVs, documents, email, and Slack...
            </span>
          </div>
        )}

        <div ref={bottomRef} />
      </main>

      {/* Bottom Input Bar */}
      <footer className="sticky bottom-0 z-20 border-t border-slate-800/80 bg-slate-950/95 backdrop-blur-md">
        <form
          onSubmit={handleSubmit}
          className="mx-auto max-w-5xl px-4 py-3 flex items-center gap-2.5"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask an investigation question (e.g., CR-208 payout or S3 exposure)..."
            disabled={isLoading}
            className="flex-1 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-hidden disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-500 transition-colors disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer"
          >
            {isLoading ? "Investigating..." : "Send"}
          </button>
        </form>
      </footer>

      <CitationModal
        selected={selectedCitation}
        onClose={() => setSelectedCitation(null)}
      />
    </div>
  );
}
