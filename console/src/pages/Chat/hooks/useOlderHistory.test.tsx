import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderHook } from "@testing-library/react";
import type { IAgentScopeRuntimeWebUIRef } from "@agentscope-ai/chat";

vi.mock("@agentscope-ai/chat", () => ({}));
vi.mock("../sessionApi", () => ({
  default: {
    hasOlderMessages: vi.fn(),
    loadOlderMessages: vi.fn(),
  },
}));

import sessionApi from "../sessionApi";
import {
  distanceToTop,
  isNearTop,
  shouldLoadOlder,
  useOlderHistory,
} from "./useOlderHistory";

function mountList(options: { sdkHasMore: boolean; scrollTop: number }) {
  const root = document.createElement("div");
  const scroller = document.createElement("div");
  scroller.className =
    "x-chat-anywhere-message-list-bubble-scroll x-bubble-list-order-desc";
  Object.defineProperties(scroller, {
    scrollHeight: { value: 5000 },
    clientHeight: { value: 800 },
    scrollTop: { value: options.scrollTop, writable: true },
  });
  if (options.sdkHasMore) {
    const more = document.createElement("div");
    more.className = "x-bubble-list-load-more";
    scroller.appendChild(more);
  }
  root.appendChild(scroller);
  document.body.appendChild(root);
  return { root, scroller };
}

describe("scroll position of the bottom-up message list", () => {
  it("measures the distance to the oldest shown message", () => {
    expect(distanceToTop(0, 5000, 800)).toBe(4200);
    expect(distanceToTop(-4200, 5000, 800)).toBe(0);
    expect(distanceToTop(0, 500, 800)).toBe(0);
  });

  it("is near the top within a viewport of it", () => {
    expect(isNearTop(0, 5000, 800)).toBe(false);
    expect(isNearTop(-3500, 5000, 800)).toBe(true);
    // A list too short to scroll is always at its top.
    expect(isNearTop(0, 500, 800)).toBe(true);
  });
});

describe("shouldLoadOlder", () => {
  afterEach(() => {
    document.body.innerHTML = "";
  });

  it("loads when the reader is near the top and the SDK has shown all", () => {
    const { root } = mountList({ sdkHasMore: false, scrollTop: -4000 });
    expect(shouldLoadOlder(root)).toBe(true);
  });

  it("waits while the SDK still reveals loaded messages", () => {
    const { root } = mountList({ sdkHasMore: true, scrollTop: -4000 });
    expect(shouldLoadOlder(root)).toBe(false);
  });

  it("waits while the reader is far from the top", () => {
    const { root } = mountList({ sdkHasMore: false, scrollTop: 0 });
    expect(shouldLoadOlder(root)).toBe(false);
  });

  it("does nothing before the list is mounted", () => {
    expect(shouldLoadOlder(document.createElement("div"))).toBe(false);
  });
});

describe("useOlderHistory", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
    document.body.innerHTML = "";
  });

  it("puts the older page in front of the session's messages", async () => {
    const { root, scroller } = mountList({ sdkHasMore: false, scrollTop: 0 });
    const setSessionMessages = vi.fn();
    const chatRef = {
      current: {
        messages: { setSessionMessages },
      } as unknown as IAgentScopeRuntimeWebUIRef,
    };
    vi.mocked(sessionApi.hasOlderMessages).mockReturnValue(true);
    vi.mocked(sessionApi.loadOlderMessages).mockResolvedValue({
      messages: [{ id: "old" }] as never,
      hasMore: false,
    });

    renderHook(() => useOlderHistory(chatRef, { current: root }, "chat-1"));

    // Far from the top: nothing is requested.
    scroller.dispatchEvent(new Event("scroll"));
    await vi.advanceTimersByTimeAsync(1000);
    expect(sessionApi.loadOlderMessages).not.toHaveBeenCalled();

    scroller.scrollTop = -4000;
    // A scroll of anything else is ignored.
    root.dispatchEvent(new Event("scroll"));
    await vi.advanceTimersByTimeAsync(50);
    expect(sessionApi.loadOlderMessages).not.toHaveBeenCalled();
    scroller.dispatchEvent(new Event("scroll"));
    await vi.advanceTimersByTimeAsync(50);

    expect(sessionApi.loadOlderMessages).toHaveBeenCalledWith(
      "chat-1",
      expect.any(AbortSignal),
    );
    expect(setSessionMessages).toHaveBeenCalledTimes(1);
    const [sessionId, update] = setSessionMessages.mock.calls[0];
    expect(sessionId).toBe("chat-1");
    expect(update([{ id: "shown" }])).toEqual([
      { id: "old", history: true },
      { id: "shown" },
    ]);
  });

  it("backs off after a failed load", async () => {
    const { root } = mountList({ sdkHasMore: false, scrollTop: -4000 });
    const chatRef = { current: null };
    vi.mocked(sessionApi.hasOlderMessages).mockReturnValue(true);
    vi.mocked(sessionApi.loadOlderMessages).mockRejectedValue(
      new Error("offline"),
    );
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    renderHook(() => useOlderHistory(chatRef, { current: root }, "chat-1"));
    await vi.advanceTimersByTimeAsync(3000);
    expect(sessionApi.loadOlderMessages).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(4000);
    expect(sessionApi.loadOlderMessages).toHaveBeenCalledTimes(2);
    warn.mockRestore();
  });
});
