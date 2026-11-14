import { describe, expect, it, vi } from "vitest";
import type { IAgentScopeRuntimeWebUIMessage } from "@agentscope-ai/chat";

vi.mock("@agentscope-ai/chat", () => ({}));

import {
  prependOlderHistory,
  readHistoryCursor,
  receivedUserMessages,
  stampHistoryCursor,
} from "./historyPaging";

const cards = (...ids: string[]) =>
  ids.map((id) => ({ id })) as unknown as IAgentScopeRuntimeWebUIMessage[];

const ids = (messages: IAgentScopeRuntimeWebUIMessage[]) =>
  messages.map((message) => message.id);

describe("the history cursor on a message list", () => {
  it("is read back from the list's first card", () => {
    const list = stampHistoryCursor(cards("a", "b"), "cursor-a", true);

    expect(ids(list)).toEqual(["a", "b"]);
    expect(readHistoryCursor(list)).toEqual({
      before: "cursor-a",
      hasMore: true,
    });
  });

  it("is absent on a list that was not loaded from history", () => {
    expect(readHistoryCursor(cards("a"))).toBeNull();
    expect(readHistoryCursor([])).toBeNull();
    expect(readHistoryCursor(undefined)).toBeNull();
    expect(stampHistoryCursor([], "cursor", true)).toEqual([]);
    expect(
      readHistoryCursor(stampHistoryCursor(cards("a"), null, true)),
    ).toBeNull();
  });
});

describe("prependOlderHistory", () => {
  const shown = stampHistoryCursor(cards("c", "d"), "cursor-c", true);

  it("puts the page in front and moves the cursor to its start", () => {
    const list = prependOlderHistory(
      shown,
      { messages: cards("a", "b"), cursor: "cursor-a", hasMore: true },
      "cursor-c",
    );

    expect(ids(list)).toEqual(["a", "b", "c", "d"]);
    expect(readHistoryCursor(list)).toEqual({
      before: "cursor-a",
      hasMore: true,
    });
    expect(list.slice(0, 2).every((card) => card.history)).toBe(true);
    expect(list[2].history).toBeUndefined();
  });

  it("leaves a list alone that no longer starts where the page was asked", () => {
    const replaced = stampHistoryCursor(cards("x", "y"), "cursor-x", true);

    expect(
      prependOlderHistory(
        replaced,
        { messages: cards("a", "b"), cursor: "cursor-a", hasMore: true },
        "cursor-c",
      ),
    ).toBe(replaced);
    expect(
      prependOlderHistory(
        cards("local"),
        { messages: cards("a"), cursor: "cursor-a", hasMore: true },
        "cursor-c",
      ),
    ).toEqual(cards("local"));
  });

  it("does not add the same page twice", () => {
    const page = {
      messages: cards("a", "b"),
      cursor: "cursor-a",
      hasMore: true,
    };
    const once = prependOlderHistory(shown, page, "cursor-c");

    expect(prependOlderHistory(once, page, "cursor-c")).toBe(once);
  });

  it("moves the cursor past a page with nothing to show", () => {
    const list = prependOlderHistory(
      shown,
      { messages: [], cursor: "cursor-a", hasMore: true },
      "cursor-c",
    );

    expect(ids(list)).toEqual(["c", "d"]);
    expect(readHistoryCursor(list)).toEqual({
      before: "cursor-a",
      hasMore: true,
    });
  });

  it("stops at the beginning, and when the history above is unreachable", () => {
    const atStart = prependOlderHistory(
      shown,
      { messages: cards("a"), cursor: "cursor-a", hasMore: false },
      "cursor-c",
    );
    const lost = prependOlderHistory(
      shown,
      { messages: [], cursor: null, hasMore: false },
      "cursor-c",
    );

    expect(readHistoryCursor(atStart)?.hasMore).toBe(false);
    expect(ids(lost)).toEqual(["c", "d"]);
    expect(readHistoryCursor(lost)).toEqual({
      before: "cursor-c",
      hasMore: false,
    });
  });
});

describe("receivedUserMessages", () => {
  it("gives confirmed ids the shape receipt reconciliation reads", () => {
    expect(receivedUserMessages(["a"])).toEqual([
      { role: "user", metadata: { qwenpaw_client_message_id: "a" } },
    ]);
    expect(receivedUserMessages(null)).toEqual([]);
  });
});
