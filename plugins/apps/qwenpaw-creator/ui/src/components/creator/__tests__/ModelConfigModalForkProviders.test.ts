// Local fork providers (Codex Image 2 OAuth bridge, xAI Grok Imagine).
// Upstream moved the preset coverage into ModelConfigModal.test.tsx; these
// pure checks only pin the fork's additions to the protocol tables.
import { describe, expect, it } from "vitest";
import {
  CODEX_IMAGE2_PROTOCOL,
  GROK_IMAGINE_PROTOCOL,
  IMAGE_PROTOCOLS,
  PROTOCOL_LABEL_KEYS,
  VIDEO_PROTOCOLS,
  modelTypeRequiresHttpCredentials,
} from "@/components/creator/ModelConfigModal";
import type { ModelConfigItem } from "@/contracts/creator";

const imageItem: ModelConfigItem = {
  enabled: true,
  model_name: "gpt-image-2",
  api_key: "",
  base_url: "",
  protocol: "OpenAI 协议",
  custom_protocol: "",
};

describe("ModelConfigModal fork providers", () => {
  it("offers Codex Image 2 without requiring HTTP credentials", () => {
    expect(IMAGE_PROTOCOLS).toContain(CODEX_IMAGE2_PROTOCOL);
    expect(
      modelTypeRequiresHttpCredentials("image", {
        ...imageItem,
        protocol: CODEX_IMAGE2_PROTOCOL,
      }),
    ).toBe(false);
    expect(modelTypeRequiresHttpCredentials("image", imageItem)).toBe(true);
    expect(
      modelTypeRequiresHttpCredentials("video", {
        ...imageItem,
        protocol: CODEX_IMAGE2_PROTOCOL,
      }),
    ).toBe(true);
  });

  it("offers Grok Imagine image and video protocols with labels", () => {
    expect(IMAGE_PROTOCOLS).toContain(GROK_IMAGINE_PROTOCOL);
    expect(VIDEO_PROTOCOLS).toContain(GROK_IMAGINE_PROTOCOL);
    expect(PROTOCOL_LABEL_KEYS[GROK_IMAGINE_PROTOCOL]).toBe(
      "modelConfig.protocols.grokImagine",
    );
    expect(PROTOCOL_LABEL_KEYS[CODEX_IMAGE2_PROTOCOL]).toBe(
      "modelConfig.protocols.codexImage2",
    );
  });
});
