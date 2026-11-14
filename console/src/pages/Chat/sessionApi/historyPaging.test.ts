import { describe, expect, it, vi } from "vitest";
import type { IAgentScopeRuntimeWebUIMessage } from "@agentscope-ai/chat";

vi.mock("@agentscope-ai/chat", () => ({}));

import {
  keepLoadedHistory,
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

describe("a list edited after it was loaded", () => {
  it("still says where it continues when its first card is removed", () => {
    const list = stampHistoryCursor(cards("a", "b", "c"), "cursor-a", true);

    expect(readHistoryCursor(list.slice(1))).toEqual({
      before: "cursor-a",
      hasMore: true,
    });
  });

  it("continues where its oldest loaded page does", () => {
    const newest = stampHistoryCursor(cards("c", "d"), "cursor-c", true);
    const list = prependOlderHistory(
      newest,
      { messages: cards("a", "b"), cursor: "cursor-a", hasMore: true },
      "cursor-c",
    );

    // Without the older page's first card the rest of that page answers.
    expect(readHistoryCursor(list.slice(1))?.before).toBe("cursor-a");
    // Only once the whole older page is gone does the newer one.
    expect(readHistoryCursor(list.slice(2))?.before).toBe("cursor-c");
  });
});

/** A request card as built from the backend user message `id`. */
const userCard = (id: string) =>
  ({
    id: `card-${id}`,
    role: "user",
    cards: [{ data: { input: [{ metadata: { original_id: id } }] } }],
  }) as unknown as IAgentScopeRuntimeWebUIMessage;

const replyCard = (id: string) =>
  ({ id: `card-${id}`, role: "assistant" }) as IAgentScopeRuntimeWebUIMessage;

describe("keepLoadedHistory", () => {
  // Two pages on screen: an older one the reader scrolled up to, then the
  // page the chat opened with, then a turn streamed since.
  const older = stampHistoryCursor(
    [userCard("u1"), replyCard("r1")],
    "u1",
    true,
  );
  const opened = stampHistoryCursor(
    [userCard("u2"), replyCard("r2")],
    "u2",
    true,
  );
  const live = [userCard("u3"), replyCard("r3")];
  const onScreen = [...older, ...opened, ...live];

  it("keeps the pages above where the fresh page begins", () => {
    const fresh = stampHistoryCursor(
      [userCard("u2"), replyCard("r2"), userCard("u3"), replyCard("r3+")],
      "u2",
      true,
    );

    const list = keepLoadedHistory(onScreen, fresh);

    expect(ids(list)).toEqual([
      "card-u1",
      "card-r1",
      "card-u2",
      "card-r2",
      "card-u3",
      "card-r3+",
    ]);
    expect(readHistoryCursor(list)?.before).toBe("u1");
  });

  it("keeps them when the fresh page begins at a turn streamed since", () => {
    const fresh = stampHistoryCursor(
      [userCard("u3"), replyCard("r3+")],
      "u3",
      true,
    );

    expect(ids(keepLoadedHistory(onScreen, fresh))).toEqual([
      "card-u1",
      "card-r1",
      "card-u2",
      "card-r2",
      "card-u3",
      "card-r3+",
    ]);
  });

  it("takes the fresh page alone when it does not join the list", () => {
    const moved = stampHistoryCursor(
      [userCard("u9"), replyCard("r9")],
      "u9",
      true,
    );
    const sameStart = stampHistoryCursor([userCard("u1")], "u1", false);
    const unstamped = [userCard("u2")];

    // The chat moved on by more than a page: a gap would be left.
    expect(keepLoadedHistory(onScreen, moved)).toBe(moved);
    // It begins where the list does: nothing above to keep.
    expect(keepLoadedHistory(onScreen, sameStart)).toBe(sameStart);
    // Not a page of history at all.
    expect(keepLoadedHistory(onScreen, unstamped)).toBe(unstamped);
  });

  it("finds a turn sent in this visit, whose card has no backend id", () => {
    // The SDK made this card when the turn was sent; the fresh page now
    // begins at that turn because its reply grew past a page.
    const sent = (text: string) =>
      ({
        id: `live-${text}`,
        role: "user",
        cards: [{ data: { input: [{ content: [{ type: "text", text }] }] } }],
      }) as unknown as IAgentScopeRuntimeWebUIMessage;
    const fromBackend = (id: string, text: string) =>
      ({
        ...userCard(id),
        cards: [
          {
            data: {
              input: [
                {
                  metadata: { original_id: id },
                  content: [{ type: "text", text }],
                },
              ],
            },
          },
        ],
      }) as unknown as IAgentScopeRuntimeWebUIMessage;
    const list = [...older, ...opened, sent("do it"), replyCard("live")];
    const fresh = stampHistoryCursor(
      [fromBackend("u3", "do it"), replyCard("r3")],
      "u3",
      true,
    );

    expect(ids(keepLoadedHistory(list, fresh))).toEqual([
      "card-u1",
      "card-r1",
      "card-u2",
      "card-r2",
      "card-u3",
      "card-r3",
    ]);

    // A different message in that place is not it: the page stands alone.
    const other = stampHistoryCursor(
      [fromBackend("u9", "something else"), replyCard("r9")],
      "u9",
      true,
    );
    expect(keepLoadedHistory(list, other)).toBe(other);
  });

  it("does not keep cards that were never loaded from history", () => {
    // A list of live turns only: what is above the fresh page's start has
    // no cursor, so older history would be loaded on top of it again.
    const fresh = stampHistoryCursor(
      [userCard("u3"), replyCard("r3+")],
      "u3",
      true,
    );
    const liveOnly = [userCard("u2"), replyCard("r2"), ...live];

    expect(keepLoadedHistory(liveOnly, fresh)).toBe(fresh);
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
