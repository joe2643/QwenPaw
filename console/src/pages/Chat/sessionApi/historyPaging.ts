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
 * list's first card, not in a store of its own: whatever list is on screen
 * says where it continues, so a list that was replaced, reloaded or never
 * applied cannot leave a cursor behind that points somewhere else.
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

/** Record on a list's first card where its history continues. */
export function stampHistoryCursor(
  messages: IAgentScopeRuntimeWebUIMessage[],
  cursor: string | null | undefined,
  hasMore: boolean | null | undefined,
): IAgentScopeRuntimeWebUIMessage[] {
  if (messages.length === 0 || !cursor) return messages;
  const first: HistoryCard = {
    ...messages[0],
    historyCursor: cursor,
    historyHasMore: !!hasMore,
  };
  return [first, ...messages.slice(1)];
}

/** Where the history continues above this list, if it says. */
export function readHistoryCursor(
  messages: readonly IAgentScopeRuntimeWebUIMessage[] | undefined,
): HistoryCursor | null {
  const first = messages?.[0] as HistoryCard | undefined;
  if (!first?.historyCursor) return null;
  return { before: first.historyCursor, hasMore: !!first.historyHasMore };
}

/**
 * Put an older page in front of the list it was loaded for.
 *
 * `loadedBefore` is the cursor the page was asked with. If the list no
 * longer starts there (it was replaced while the page loaded) the page
 * belongs to a list that is gone, and the current one is left alone.
 */
export function prependOlderHistory(
  previous: IAgentScopeRuntimeWebUIMessage[],
  page: OlderHistoryPage,
  loadedBefore: string,
): IAgentScopeRuntimeWebUIMessage[] {
  if (readHistoryCursor(previous)?.before !== loadedBefore) return previous;
  if (page.messages.length === 0) {
    // Nothing to show from this page: only move the cursor past it, or
    // mark the top as reached.
    const first: HistoryCard = {
      ...previous[0],
      historyCursor: page.cursor ?? loadedBefore,
      historyHasMore: page.hasMore && !!page.cursor,
    };
    return [first, ...previous.slice(1)];
  }
  const older = stampHistoryCursor(
    page.messages,
    page.cursor ?? loadedBefore,
    page.hasMore && !!page.cursor,
  ).map((message) => ({ ...message, history: true }));
  return [...older, ...previous];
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
