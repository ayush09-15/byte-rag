import type { ReactNode } from "react";

const CITATION_TOKEN_RE = /(\[[A-Za-z][A-Za-z0-9_-]{1,15}:\s*[^\]\r\n]+\])/g;

interface CitationPillProps {
  citation: string;
  onSelect: (citation: string) => void;
}

export function CitationPill({ citation, onSelect }: CitationPillProps) {
  return (
    <button
      type="button"
      onClick={() => onSelect(citation)}
      title="Click to inspect retrieved source evidence"
      className="inline-flex items-center rounded-md border border-indigo-500/35 bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[11px] font-medium text-indigo-200 hover:border-indigo-400 hover:bg-indigo-500/25 transition-colors cursor-pointer align-baseline"
    >
      {citation}
    </button>
  );
}

interface CitationTextProps {
  text: string;
  onSelectCitation: (citation: string) => void;
}

export function CitationText({ text, onSelectCitation }: CitationTextProps) {
  const parts = text.split(CITATION_TOKEN_RE);
  const nodes: ReactNode[] = parts.map((part, idx) => {
    if (part.startsWith("[") && part.endsWith("]") && part.includes(":")) {
      return <CitationPill key={`${idx}-${part}`} citation={part} onSelect={onSelectCitation} />;
    }
    return <span key={idx}>{part}</span>;
  });

  return <>{nodes}</>;
}
