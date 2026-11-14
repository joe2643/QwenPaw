import { describe, expect, it, vi } from "vitest";
import type { ChatHistory, Message } from "../../../api/types";
import { HistoryPager, type FetchHistoryPage } from "./historyPager";

const message = (id: string) => ({ id, role: "user" }) as unknown as Message;

const page = (
  ids: string[],
  extra: Partial<ChatHistory> = {},
): ChatHistory => ({
  messages: ids.map(message),
  status: "idle",
  has_more: true,
  oldest_cursor: ids[0],
  ...extra,
});

const ids = (history: { messages: Message[] } | null) =>
  history?.messages.map((item) => item.id);

describe("HistoryPager", () => {
  it("opens a chat with its newest page only", async () => {
    const fetchPage = vi
      .fn<FetchHistoryPage>()
      .mockResolvedValue(page(["m8", "m9"]));
    const pager = new HistoryPager(fetchPage, 2);

    const history = await pager.load("chat");

    expect(fetchPage).toHaveBeenCalledWith("chat", { limit: 2 }, undefined);
    expect(ids(history)).toEqual(["m8", "m9"]);
    expect(pager.hasOlder("chat")).toBe(true);
  });

  it("loads older pages one by one until there are none", async () => {
    const fetchPage = vi
      .fn<FetchHistoryPage>()
      .mockResolvedValueOnce(page(["m8", "m9"]))
      .mockResolvedValueOnce(page(["m6", "m7"]))
      .mockResolvedValueOnce(page(["m5"], { has_more: false }));
    const pager = new HistoryPager(fetchPage, 2);
    await pager.load("chat");

    const first = await pager.loadOlder("chat");
    const second = await pager.loadOlder("chat");

    expect(fetchPage).toHaveBeenNthCalledWith(
      2,
      "chat",
      { before: "m8", limit: 2 },
      undefined,
    );
    expect(fetchPage).toHaveBeenNthCalledWith(
      3,
      "chat",
      { before: "m6", limit: 2 },
      undefined,
    );
    expect(ids(first)).toEqual(["m6", "m7"]);
    expect(second).toEqual({ messages: [message("m5")], hasMore: false });
    expect(pager.hasOlder("chat")).toBe(false);
    expect(await pager.loadOlder("chat")).toBeNull();
    expect(fetchPage).toHaveBeenCalledTimes(3);
  });

  it("keeps the loaded pages in front when the chat is refreshed", async () => {
    const fetchPage = vi
      .fn<FetchHistoryPage>()
      .mockResolvedValueOnce(page(["m8", "m9"]))
      .mockResolvedValueOnce(page(["m6", "m7"]))
      .mockResolvedValueOnce(
        page(["m8", "m9", "m10"], { since_found: true, oldest_cursor: "m8" }),
      );
    const pager = new HistoryPager(fetchPage, 2);
    await pager.load("chat");
    await pager.loadOlder("chat");

    const refreshed = await pager.load("chat");

    expect(fetchPage).toHaveBeenLastCalledWith(
      "chat",
      { since: "m8", limit: 2 },
      undefined,
    );
    expect(ids(refreshed)).toEqual(["m6", "m7", "m8", "m9", "m10"]);
    expect(pager.hasOlder("chat")).toBe(true);
  });

  it("starts over when the first page's start no longer exists", async () => {
    const fetchPage = vi
      .fn<FetchHistoryPage>()
      .mockResolvedValueOnce(page(["m8", "m9"]))
      .mockResolvedValueOnce(page(["m6", "m7"]))
      .mockResolvedValueOnce(
        page(["n1"], { since_found: false, has_more: false }),
      )
      .mockResolvedValueOnce(page(["n1", "n2"], { since_found: true }));
    const pager = new HistoryPager(fetchPage, 2);
    await pager.load("chat");
    await pager.loadOlder("chat");

    expect(ids(await pager.load("chat"))).toEqual(["n1"]);
    expect(pager.hasOlder("chat")).toBe(false);
    expect(ids(await pager.load("chat"))).toEqual(["n1", "n2"]);
    expect(fetchPage).toHaveBeenLastCalledWith(
      "chat",
      { since: "n1", limit: 2 },
      undefined,
    );
  });

  it("makes one request for concurrent older loads", async () => {
    const fetchPage = vi
      .fn<FetchHistoryPage>()
      .mockResolvedValueOnce(page(["m8", "m9"]))
      .mockResolvedValueOnce(page(["m6", "m7"]));
    const pager = new HistoryPager(fetchPage, 2);
    await pager.load("chat");

    const [first, second] = await Promise.all([
      pager.loadOlder("chat"),
      pager.loadOlder("chat"),
    ]);

    expect(first).toBe(second);
    expect(fetchPage).toHaveBeenCalledTimes(2);
  });

  it("drops an older page that arrives after a reset", async () => {
    let release: (history: ChatHistory) => void = () => undefined;
    const fetchPage = vi
      .fn<FetchHistoryPage>()
      .mockResolvedValueOnce(page(["m8", "m9"]))
      .mockReturnValueOnce(
        new Promise<ChatHistory>((resolve) => {
          release = resolve;
        }),
      );
    const pager = new HistoryPager(fetchPage, 2);
    await pager.load("chat");
    const older = pager.loadOlder("chat");

    pager.reset("chat");
    release(page(["m6", "m7"]));

    expect(await older).toBeNull();
    expect(pager.hasOlder("chat")).toBe(false);
  });

  it("treats a backend without paging as one complete page", async () => {
    const fetchPage = vi.fn<FetchHistoryPage>().mockResolvedValue({
      messages: [message("m1"), message("m2")],
      status: "idle",
    });
    const pager = new HistoryPager(fetchPage, 2);

    expect(ids(await pager.load("chat"))).toEqual(["m1", "m2"]);
    expect(pager.hasOlder("chat")).toBe(false);
    expect(ids(await pager.load("chat"))).toEqual(["m1", "m2"]);
    expect(fetchPage).toHaveBeenLastCalledWith("chat", { limit: 2 }, undefined);
  });
});
