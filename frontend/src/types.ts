export type Mode = "private" | "public";

export interface EndpointSummary {
  provider_mode: string;
  tts_provider: string;
  chat_host: string;
  vision_host: string;
  tts_host: string;
}

export interface ContextBudgetSnapshot {
  domain: Mode;
  estimation_method?: string;
  limit_units?: number;
  estimated_units?: number;
  limit_tokens: number;
  total_tokens: number;
  l0_persona_tokens: number;
  l1_facts_tokens: number;
  l1_facts_count: number;
  l2_summary_tokens: number;
  l3_resume_tokens: number;
  l4_history_tokens: number;
  l4_history_messages: number;
  current_turn_truncated?: boolean;
}

export interface ModeStateSnapshot {
  mode: Mode;
  mode_epoch: number;
  turn_id: number;
  provider_mode?: string;
  endpoints?: EndpointSummary;
  is_controller?: boolean;
  controller_paired?: boolean;
  controller_online?: boolean;
  control_token?: string;
  has_suspended: boolean;
  suspended_preview: null;
  last_cut_ms: number | null;
  private_memory_count: number | null;
  public_memory_count: number;
  last_public_request_payload: Record<string, unknown> | null;
  context_budget?: ContextBudgetSnapshot | null;
  recent_events: Array<Record<string, unknown>>;
}

export interface ChatBubble {
  id: string;
  role: "user" | "assistant";
  text: string;
  mode: Mode;
}

export interface GazeTarget {
  x: number; // -1 (left) to +1 (right)
  y: number; // -1 (down) to +1 (up)
  leanIn: number; // 0..1 when inspecting an object
  glanceMode: "user" | "object" | "bystander";
}
