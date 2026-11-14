import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderHook } from "@testing-library/react";
import type { IAgentScopeRuntimeWebUIRef } from "@agentscope-ai/chat";

vi.mock("@agentscope-ai/chat", () => ({}));
vi.mock("../sessionApi", () => ({
  default: { loadOlderMessages: vi.fn() },
}));

import sessionApi from "../sessionApi";
import { stampHistoryCursor } from "../sessionApi/historyPaging";
import {
  distanceToTop,
  isNearTop,
  shouldLoadOlder,
  useOlderHistory,
} from "./useOlderHistory";

function mountList(options: {
  sdkHasMore: boolean;
  scrollTop: number;
  clientHeight?: number;
}) {
  const root = document.createElement("div");
  const scroller = document.createElement("div");
  scroller.className =
    "x-chat-anywhere-message-list-bubble-scroll x-bubble-list-order-desc";
  Object.defineProperties(scroller, {
    scrollHeight: { value: 5000 },
    clientHeight: { value: options.clientHeight ?? 800 },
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

  it("does nothing while the list is hidden", () => {
    const { root } = mountList({
      sdkHasMore: false,
      scrollTop: 0,
      clientHeight: 0,
    });
    expect(shouldLoadOlder(root)).toBe(false);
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

  /** A stand-in for the SDK's message store of one session. */
  function chatWith(list: unknown[]) {
    const store = { list };
    const setSessionMessages = vi.fn(
      (_id: string, update: (previous: unknown[]) => unknown[]) => {
        store.list = update(store.list);
      },
    );
    const chatRef = {
      current: {
        messages: {
          getSessionMessages: () => store.list,
          setSessionMessages,
        },
      } as unknown as IAgentScopeRuntimeWebUIRef,
    };
    return { chatRef, store, setSessionMessages };
  }

  const shown = () =>
    stampHistoryCursor([{ id: "shown" }] as never, "cursor-shown", true);

  it("puts the older page in front of the session's messages", async () => {
    const { root, scroller } = mountList({ sdkHasMore: false, scrollTop: 0 });
    const { chatRef, store } = chatWith(shown());
    vi.mocked(sessionApi.loadOlderMessages).mockResolvedValue({
      messages: [{ id: "old" }] as never,
      cursor: "cursor-old",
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
      "cursor-shown",
      expect.any(AbortSignal),
    );
    expect(store.list.map((card) => (card as { id: string }).id)).toEqual([
      "old",
      "shown",
    ]);
    // The beginning was reached: nothing more is asked.
    await vi.advanceTimersByTimeAsync(3000);
    expect(sessionApi.loadOlderMessages).toHaveBeenCalledTimes(1);
  });

  it("asks for nothing when the list has no history above it", async () => {
    const { root } = mountList({ sdkHasMore: false, scrollTop: -4000 });
    const { chatRef } = chatWith([{ id: "local" }]);

    renderHook(() => useOlderHistory(chatRef, { current: root }, "chat-1"));
    await vi.advanceTimersByTimeAsync(3000);

    expect(sessionApi.loadOlderMessages).not.toHaveBeenCalled();
  });

  it("drops a page when the list was replaced while it loaded", async () => {
    const { root } = mountList({ sdkHasMore: false, scrollTop: -4000 });
    const { chatRef, store } = chatWith(shown());
    let deliver: (page: unknown) => void = () => undefined;
    vi.mocked(sessionApi.loadOlderMessages).mockReturnValue(
      new Promise((resolve) => {
        deliver = resolve as (page: unknown) => void;
      }) as never,
    );

    renderHook(() => useOlderHistory(chatRef, { current: root }, "chat-1"));
    await vi.advanceTimersByTimeAsync(800);
    expect(sessionApi.loadOlderMessages).toHaveBeenCalledTimes(1);

    const reloaded = stampHistoryCursor(
      [{ id: "reloaded" }] as never,
      "cursor-reloaded",
      false,
    );
    store.list = reloaded;
    deliver({ messages: [{ id: "old" }], cursor: "cursor-old", hasMore: true });
    await vi.advanceTimersByTimeAsync(0);

    expect(store.list).toBe(reloaded);
  });

  it("loads the next page on request, wherever the list is scrolled", async () => {
    const { root } = mountList({ sdkHasMore: true, scrollTop: 0 });
    const { chatRef, store } = chatWith(shown());
    vi.mocked(sessionApi.loadOlderMessages).mockResolvedValue({
      messages: [{ id: "old" }] as never,
      cursor: "cursor-old",
      hasMore: false,
    });

    const { result } = renderHook(() =>
      useOlderHistory(chatRef, { current: root }, "chat-1"),
    );
    // Far from the top and the SDK still revealing: scrolling loads nothing.
    await vi.advanceTimersByTimeAsync(2000);
    expect(sessionApi.loadOlderMessages).not.toHaveBeenCalled();

    await expect(result.current()).resolves.toBe(true);
    expect(store.list).toHaveLength(2);
    // The beginning was reached.
    await expect(result.current()).resolves.toBe(false);
    expect(sessionApi.loadOlderMessages).toHaveBeenCalledTimes(1);
  });

  it("backs off after a failed load", async () => {
    const { root } = mountList({ sdkHasMore: false, scrollTop: -4000 });
    const { chatRef } = chatWith(shown());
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
