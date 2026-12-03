export type AnswerStatus = "answered" | "partial" | "insufficient_evidence";

export type SourceType =
  | "document"
  | "email"
  | "email_attachment"
  | "slack"
  | "log"
  | "csv"
  | "sql";

export interface HealthResponse {
  status: "ok";
  service: string;
  environment: string;
  version: string;
}

export interface CitedClaim {
  statement: string;
  citations: string[];
}

export interface SourceOutcome {
  source: string;
  operation: string;
  ok: boolean;
  evidence_count: number;
  error: string | null;
}

export interface CitationDetail {
  citation: string;
  source_type: SourceType;
  source_file: string;
  source_record_id: string | null;
  content: string;
  timestamp_utc: string | null;
}

export interface InvestigateResponse {
  question: string;
  status: AnswerStatus;
  answer: string;
  supported_facts: CitedClaim[];
  inferences: CitedClaim[];
  conflicts_or_gaps: string[];
  citations: string[];
  citation_details: CitationDetail[];
  route: string;
  selected_sources: string[];
  source_outcomes: SourceOutcome[];
  source_errors: Record<string, string>;
}

export interface ConversationMessage {
  id: string;
  role: "user" | "assistant" | "error";
  question: string;
  timestamp: string;
  result?: InvestigateResponse;
  errorMessage?: string;
}

export interface SelectedCitation {
  citation: string;
  detail: CitationDetail | null;
}
