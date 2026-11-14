import type { IAgentScopeRuntimeWebUIMessage } from "@agentscope-ai/chat";
import { QWENPAW_CLIENT_MESSAGE_ID_KEY } from "../../../utils/clientMessageId";

/** Messages asked for per page, counted before the backend splits a message
 *  into display parts (about half as many conversation turns). */
export const HISTORY_PAGE_LIMIT = 30;

/**
 * Where the history continues above a message list.
 *
 * A chat opens with only its newest page; older pages are loaded as the
 * reader scrolls up. The cursor for the next older page is kept on the
 * cards themselves, not in a store of its own: whatever list is on screen
 * says where it continues, so a list that was replaced, reloaded or never
 * applied cannot leave a cursor behind that points somewhere else.
 *
 * Every card of a page carries its page's cursor, and the list continues
 * where its first such card says. Removing or rebuilding one card (a
 * deleted message, a regenerated reply) therefore does not lose the place.
 */
export interface HistoryCursor {
  /** Id of the oldest backend message of the list. */
  before: string;
  /** Whether older messages exist before it. */
  hasMore: boolean;
}

type HistoryCard = IAgentScopeRuntimeWebUIMessage & {
  historyCursor?: string;
  historyHasMore?: boolean;
};

/** One older page, as cards, with where the history continues above it. */
export interface OlderHistoryPage {
  messages: IAgentScopeRuntimeWebUIMessage[];
  /** Null when the history above cannot be reached any more. */
  cursor: string | null;
  hasMore: boolean;
}

/** Record on the cards of one page where the history continues above it. */
export function stampHistoryCursor(
  messages: IAgentScopeRuntimeWebUIMessage[],
  cursor: string | null | undefined,
  hasMore: boolean | null | undefined,
): IAgentScopeRuntimeWebUIMessage[] {
  if (!cursor) return messages;
  return messages.map(
    (message): HistoryCard => ({
      ...message,
      historyCursor: cursor,
      historyHasMore: !!hasMore,
    }),
  );
}

/** Where the history continues above this list, if it says. */
export function readHistoryCursor(
  messages: readonly IAgentScopeRuntimeWebUIMessage[] | undefined,
): HistoryCursor | null {
  const first = (messages as readonly HistoryCard[] | undefined)?.find(
    (message) => message.historyCursor,
  );
  if (!first?.historyCursor) return null;
  return { before: first.historyCursor, hasMore: !!first.historyHasMore };
}

/**
 * Put an older page in front of the list it was loaded for.
 *
 * `loadedBefore` is the cursor the page was asked with. If the list no
 * longer continues there (it was replaced while the page loaded, or the
 * page was already added) the page is not for this list, which is left
 * alone.
 */
export function prependOlderHistory(
  previous: IAgentScopeRuntimeWebUIMessage[],
  page: OlderHistoryPage,
  loadedBefore: string,
): IAgentScopeRuntimeWebUIMessage[] {
  if (readHistoryCursor(previous)?.before !== loadedBefore) return previous;
  const cursor = page.cursor ?? loadedBefore;
  const hasMore = page.hasMore && !!page.cursor;
  if (page.messages.length === 0) {
    // Nothing to show from this page: only move the cursor past it, or
    // mark the top as reached, on the cards that pointed at it.
    return (previous as HistoryCard[]).map((message) =>
      message.historyCursor === loadedBefore
        ? { ...message, historyCursor: cursor, historyHasMore: hasMore }
        : message,
    );
  }
  const older = stampHistoryCursor(page.messages, cursor, hasMore).map(
    (message) => ({ ...message, history: true }),
  );
  return [...older, ...previous];
}

/** Backend id of the user message a request card was built from. */
function userMessageId(
  message: IAgentScopeRuntimeWebUIMessage,
): string | undefined {
  if (message.role !== "user") return undefined;
  const metadata = message.cards?.[0]?.data?.input?.[0]?.metadata as
    | { original_id?: unknown }
    | null
    | undefined;
  return typeof metadata?.original_id === "string"
    ? metadata.original_id
    : undefined;
}

/** Text of a request card, for telling two user messages apart. */
function userText(message: IAgentScopeRuntimeWebUIMessage): string {
  const content = message.cards?.[0]?.data?.input?.[0]?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part: { type?: string; text?: unknown }) =>
      part?.type === "text" && typeof part.text === "string" ? part.text : "",
    )
    .join("");
}

/**
 * Where a fresh page's first turn is in the list, when that turn was sent
 * in this visit. Its card was made by the chat SDK and has no backend id to
 * match. The fresh page holds the newest turns, so its first turn is the
 * list's turn the same number of turns from the end; it is taken only when
 * that card is such a live one and says the same thing.
 */
function liveTurnIndex(
  previous: IAgentScopeRuntimeWebUIMessage[],
  refreshed: IAgentScopeRuntimeWebUIMessage[],
): number {
  const first = refreshed[0];
  if (first?.role !== "user" || !userText(first)) return -1;
  let turns = refreshed.filter((message) => message.role === "user").length;
  for (let index = previous.length - 1; index >= 0; index--) {
    if (previous[index].role !== "user" || --turns > 0) continue;
    const card = previous[index];
    return !userMessageId(card) && userText(card) === userText(first)
      ? index
      : -1;
  }
  return -1;
}

/**
 * Replace a session's list with a freshly loaded one without losing the
 * older pages the reader had scrolled up to.
 *
 * A fresh load is only the newest page. It begins at the user message of a
 * turn; when the list on screen holds that message and has history loaded
 * above it, the part above is kept and the fresh page replaces the rest.
 * When it does not (the chat moved on by more than a page, or the list was
 * not loaded from history) the fresh page replaces everything, since a kept
 * part would no longer join up with it.
 */
export function keepLoadedHistory(
  previous: IAgentScopeRuntimeWebUIMessage[],
  refreshed: IAgentScopeRuntimeWebUIMessage[],
): IAgentScopeRuntimeWebUIMessage[] {
  const start = readHistoryCursor(refreshed)?.before;
  if (!start) return refreshed;
  let index = previous.findIndex((message) => userMessageId(message) === start);
  if (index < 0) index = liveTurnIndex(previous, refreshed);
  if (index <= 0) return refreshed;
  const above = previous.slice(0, index);
  if (!readHistoryCursor(above)) return refreshed;
  return [...above, ...refreshed];
}

/**
 * History entries for client message ids the backend confirmed.
 *
 * A page holds only the newest turns, so a message sent earlier is not in
 * it. The backend reports separately which of the asked ids exist anywhere
 * in the history; this gives them the shape of the user messages that
 * receipt reconciliation reads.
 */
export function receivedUserMessages(
  clientMessageIds: readonly string[] | null | undefined,
): Array<{ role: string; metadata: Record<string, string> }> {
  return (clientMessageIds ?? []).map((id) => ({
    role: "user",
    metadata: { [QWENPAW_CLIENT_MESSAGE_ID_KEY]: id },
  }));
}
