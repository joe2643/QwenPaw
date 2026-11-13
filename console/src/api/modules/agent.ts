import { request } from "../request";
import { getApiUrl } from "../config";
import { buildAuthHeaders } from "../authHeaders";
import type {
  AgentRequest,
  AgentsRunningConfig,
  EmbeddingModelConfig,
} from "../types";

export interface EmbeddingTestResponse {
  success: boolean;
  configured_dimensions: number;
  actual_dimensions: number | null;
  latency_ms: number;
  message: string;
}

export interface MemoryBackendDescriptor {
  id: string;
  label: string;
  source: string;
  available: boolean;
  metadata?: Record<string, unknown>;
}

export type TranscriptionErrorCode =
  | "TRANSCRIPTION_DISABLED"
  | "FILE_TOO_LARGE"
  | "UNSUPPORTED_FILE_TYPE";

export class TranscriptionError extends Error {
  status: number;
  code?: TranscriptionErrorCode;
  constructor(status: number, msg: string, code?: TranscriptionErrorCode) {
    super(`Transcription failed: ${status} ${msg}`);
    this.name = "TranscriptionError";
    this.status = status;
    this.code = code;
  }
}

// Agent API
export const agentApi = {
  agentRoot: () => request<unknown>("/agent/"),

  healthCheck: () => request<unknown>("/agent/health"),

  agentApi: (body: AgentRequest) =>
    request<unknown>("/console/chat", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  getProcessStatus: () => request<unknown>("/agent/admin/status"),

  shutdownSimple: () =>
    request<void>("/agent/shutdown", {
      method: "POST",
    }),

  shutdown: () =>
    request<void>("/agent/admin/shutdown", {
      method: "POST",
    }),

  getAgentRunningConfig: () =>
    request<AgentsRunningConfig>("/workspace/running-config"),

  listMemoryBackends: () =>
    request<MemoryBackendDescriptor[]>("/agents/memory/backends"),

  updateAgentRunningConfig: (config: AgentsRunningConfig, agentId?: string) =>
    request<AgentsRunningConfig>("/workspace/running-config", {
      method: "PUT",
      body: JSON.stringify(config),
      ...(agentId ? { headers: { "X-Agent-Id": agentId } } : {}),
      timeout: 10 * 60 * 1000,
    }),

  testEmbedding: (config: EmbeddingModelConfig) =>
    request<EmbeddingTestResponse>("/workspace/embedding/test", {
      method: "POST",
      body: JSON.stringify(config),
      timeout: Math.max(30, (config.health_check_timeout ?? 15) * 2 + 5) * 1000,
    }),

  getAgentLanguage: () => request<{ language: string }>("/workspace/language"),

  updateAgentLanguage: (language: string) =>
    request<{ language: string; copied_files: string[] }>(
      "/workspace/language",
      {
        method: "PUT",
        body: JSON.stringify({ language }),
      },
    ),

  getAudioMode: () => request<{ audio_mode: string }>("/workspace/audio-mode"),

  updateAudioMode: (audio_mode: string) =>
    request<{ audio_mode: string }>("/workspace/audio-mode", {
      method: "PUT",
      body: JSON.stringify({ audio_mode }),
    }),

  getTranscriptionProviders: () =>
    request<{
      providers: { id: string; name: string; available: boolean }[];
      configured_provider_id: string;
    }>("/workspace/transcription-providers"),

  updateTranscriptionProvider: (provider_id: string) =>
    request<{ provider_id: string }>("/workspace/transcription-provider", {
      method: "PUT",
      body: JSON.stringify({ provider_id }),
    }),

  getTranscriptionProviderType: () =>
    request<{ transcription_provider_type: string }>(
      "/workspace/transcription-provider-type",
    ),

  updateTranscriptionProviderType: (transcription_provider_type: string) =>
    request<{ transcription_provider_type: string }>(
      "/workspace/transcription-provider-type",
      {
        method: "PUT",
        body: JSON.stringify({ transcription_provider_type }),
      },
    ),

  getLocalWhisperStatus: () =>
    request<{
      available: boolean;
      ffmpeg_installed: boolean;
      whisper_installed: boolean;
    }>("/workspace/local-whisper-status"),

  /* ---- Fallback video model (per-agent) ---- */

  getFallbackVideoModel: () =>
    request<FallbackVideoModel>("/agent/fallback-video-model"),

  updateFallbackVideoModel: (body: FallbackVideoModel) =>
    request<FallbackVideoModel>("/agent/fallback-video-model", {
      method: "PUT",
      body: JSON.stringify(body),
    }),

  /* ---- Fallback image model (per-agent) ---- */

  /* ---- Fallback LLM model (per-agent) ---- */

  getFallbackLlmModel: () =>
    request<FallbackLlmModel>("/agent/fallback-llm-model"),

  updateFallbackLlmModel: (body: FallbackLlmModel) =>
    request<FallbackLlmModel>("/agent/fallback-llm-model", {
      method: "PUT",
      body: JSON.stringify(body),
    }),

  getFallbackImageModel: () =>
    request<FallbackImageModel>("/agent/fallback-image-model"),

  updateFallbackImageModel: (body: FallbackImageModel) =>
    request<FallbackImageModel>("/agent/fallback-image-model", {
      method: "PUT",
      body: JSON.stringify(body),
    }),

  transcribeAudio: async (file: File | Blob): Promise<{ text: string }> => {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch(getApiUrl("/workspace/transcribe"), {
      method: "POST",
      headers: buildAuthHeaders(),
      body: formData,
    });
    if (!response.ok) {
      let msg = response.statusText;
      let code: TranscriptionErrorCode | undefined;
      try {
        const body = await response.json();
        if (typeof body?.detail === "object" && body.detail !== null) {
          code = body.detail.code;
          msg = body.detail.message || msg;
        } else if (typeof body?.detail === "string") {
          msg = body.detail;
        }
      } catch {
        // response body not JSON, use status text
      }
      throw new TranscriptionError(response.status, msg, code);
    }
    return response.json();
  },
};

/**
 * Per-agent fallback video model slot.  When both fields are non-null,
 * ``view_video`` delegates to this model if the primary can't handle
 * video.  ``{provider_id: null, model: null}`` clears the slot.
 */
export interface FallbackVideoModel {
  provider_id: string | null;
  model: string | null;
}

/**
 * Per-agent fallback image model slot.  When both fields are non-null,
 * ``view_image`` delegates to this model if the primary can't handle
 * image.  ``{provider_id: null, model: null}`` clears the slot.
 */
export interface FallbackImageModel {
  provider_id: string | null;
  model: string | null;
}

/**
 * Per-agent fallback LLM slot.  Full chat-model failover: when the
 * active model still errors after its retry budget, the agent switches
 * to this model mid-turn.  ``{provider_id: null, model: null}`` clears.
 */
export interface FallbackLlmModel {
  provider_id: string | null;
  model: string | null;
}
