/**
 * The session API reads a chat's history a page at a time: the newest page
 * on open, older pages on request, and it asks the backend about messages
 * this browser sent that the newest page cannot confirm.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatHistory, ChatSpec, Message } from "../../../api";
import api from "../../../api";
import sessionApi from "../sessionApi";
import { useMessageQueueStore } from "../../../stores/messageQueueStore";
import {
  HISTORY_PAGE_LIMIT,
  readHistoryCursor,
} from "../sessionApi/historyPaging";

vi.mock("@agentscope-ai/chat", () => ({}));

const CHAT = "33333333-cccc-4ccc-8ccc-333333333333";

function spec(): ChatSpec {
  return {
    id: CHAT,
    name: "chat",
    session_id: "console:paged",
    user_id: "default",
    channel: "console",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    meta: {},
    status: "idle",
  } as unknown as ChatSpec;
}

function userMessage(id: string, text: string, clientId?: string): Message {
  return {
    id,
    role: "user",
    type: "message",
    content: [{ type: "text", text }],
    metadata: clientId
      ? { metadata: { qwenpaw_client_message_id: clientId } }
      : {},
  } as unknown as Message;
}

function reply(id: string, text: string): Message {
  return {
    id,
    role: "assistant",
    type: "message",
    content: [{ type: "text", text }],
    metadata: {},
  } as unknown as Message;
}

function page(messages: Message[], extra: Partial<ChatHistory> = {}) {
  return {
    messages,
    status: "idle",
    has_more: true,
    oldest_cursor: "cursor-1",
    ...extra,
  } as ChatHistory;
}

function lastUserText(messages: any[]): string | undefined {
  const last = messages[messages.length - 1];
  if (last?.role !== "user") return undefined;
  return last.cards?.[0]?.data?.input?.[0]?.content?.[0]?.text;
}

beforeEach(async () => {
  localStorage.clear();
  sessionApi.resetForTests();
  sessionApi.setActiveAgent("agent-paged");
  vi.spyOn(api, "listChats").mockResolvedValue([spec()]);
  await sessionApi.getSessionList();
});

afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
});

describe("paged chat history", () => {
  it("opens a chat with its newest page and where it continues", async () => {
    const getChat = vi
      .spyOn(api, "getChat")
      .mockResolvedValue(page([userMessage("m1", "hi"), reply("m2", "yo")]));

    const session = await sessionApi.getSession(CHAT);

    expect(getChat).toHaveBeenCalledWith(CHAT, {
      signal: undefined,
      include_app_owned: false,
      limit: HISTORY_PAGE_LIMIT,
    });
    expect(session.messages).toHaveLength(2);
    expect(readHistoryCursor(session.messages)).toEqual({
      before: "cursor-1",
      hasMore: true,
    });
  });

  it("loads the page before a cursor as cards", async () => {
    const getChat = vi.spyOn(api, "getChat").mockResolvedValue(
      page([userMessage("m1", "hi"), reply("m2", "yo")], {
        oldest_cursor: "cursor-0",
        has_more: false,
        cursor_found: true,
      }),
    );

    const older = await sessionApi.loadOlderMessages(CHAT, "cursor-1");

    expect(getChat).toHaveBeenCalledWith(CHAT, {
      signal: undefined,
      include_app_owned: false,
      limit: HISTORY_PAGE_LIMIT,
      before: "cursor-1",
    });
    expect(older?.messages).toHaveLength(2);
    expect(older).toMatchObject({ cursor: "cursor-0", hasMore: false });
  });

  it("reports an unknown cursor as unreachable, not as more to load", async () => {
    vi.spyOn(api, "getChat").mockResolvedValue({
      messages: [],
      status: "idle",
      has_more: false,
      cursor_found: false,
    } as ChatHistory);

    expect(await sessionApi.loadOlderMessages(CHAT, "gone")).toEqual({
      messages: [],
      cursor: null,
      hasMore: false,
    });
  });

  it("drops an older page that arrives after the agent changed", async () => {
    let deliver: (history: ChatHistory) => void = () => undefined;
    vi.spyOn(api, "getChat").mockReturnValue(
      new Promise<ChatHistory>((resolve) => {
        deliver = resolve;
      }),
    );
    const loading = sessionApi.loadOlderMessages(CHAT, "cursor-1");

    sessionApi.setActiveAgent("another-agent");
    deliver(page([userMessage("m1", "hi")]));

    expect(await loading).toBeNull();
  });

  it("asks about a sent message the newest page does not hold", async () => {
    sessionApi.setLastUserMessage(CHAT, "sent earlier", undefined, "client-1");
    const getChat = vi.spyOn(api, "getChat").mockResolvedValue(
      page([userMessage("m8", "later"), reply("m9", "ok")], {
        known_client_message_ids: ["client-1"],
      }),
    );

    const session = await sessionApi.getSession(CHAT);

    expect(getChat).toHaveBeenCalledWith(
      CHAT,
      expect.objectContaining({ client_message_ids: ["client-1"] }),
    );
    // Confirmed by the backend: not shown again below the newer turn.
    expect(session.messages).toHaveLength(2);
    expect(lastUserText(session.messages)).toBeUndefined();
  });

  it("asks about queued messages that are only persisted so far", async () => {
    // The queue store is filled from storage after the first history load.
    const store = useMessageQueueStore.getState();
    store.enqueue(CHAT, { text: "queued", agentId: "agent-paged" });
    const queued = store.getQueue(CHAT)[0];
    store.persistToStorage(CHAT);
    useMessageQueueStore.setState({ queues: {}, runStates: {} });
    const getChat = vi.spyOn(api, "getChat").mockResolvedValue(
      page([userMessage("m8", "later"), reply("m9", "ok")], {
        known_client_message_ids: [String(queued.clientMessageId)],
      }),
    );

    await sessionApi.getSession(CHAT);

    expect(getChat).toHaveBeenCalledWith(
      CHAT,
      expect.objectContaining({
        client_message_ids: [queued.clientMessageId],
      }),
    );
    // Delivered already: it must not be sent again.
    expect(useMessageQueueStore.getState().getQueue(CHAT)).toEqual([]);
  });

  it("keeps showing a sent message the history does not hold yet", async () => {
    sessionApi.setLastUserMessage(CHAT, "not saved yet", undefined, "client-2");
    vi.spyOn(api, "getChat").mockResolvedValue(
      page([userMessage("m8", "later"), reply("m9", "ok")], {
        known_client_message_ids: [],
      }),
    );

    const session = await sessionApi.getSession(CHAT);

    expect(lastUserText(session.messages)).toBe("not saved yet");
  });
});
