import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "@/test/common_setup";
import ClaudeAuthBanner from "./index";

const mocks = vi.hoisted(() => ({
  getClaudeOAuthStatus: vi.fn(),
  startOAuth: vi.fn(),
  completeOAuth: vi.fn(),
}));

vi.mock("@/api/modules/provider", () => ({
  providerApi: {
    getClaudeOAuthStatus: mocks.getClaudeOAuthStatus,
    startOAuth: mocks.startOAuth,
    completeOAuth: mocks.completeOAuth,
  },
}));

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, opts?: Record<string, unknown>) =>
      fallback.replace(/{{(\w+)}}/g, (_m, k: string) => String(opts?.[k])),
  }),
}));

function status(state: string, expiresInS = 0) {
  return {
    logged_in: state === "ok" || state === "expiring",
    state,
    credentials_path: "/home/u/.claude-copaw/.credentials.json",
    expires_in_s: expiresInS,
    scopes: [],
    subscription: "max",
    borrowed_from:
      state === "borrowed" ? "/home/u/.claude/.credentials.json" : null,
    error:
      state === "ok" || state === "expiring" ? null : "Refresh token expired",
  };
}

beforeEach(() => {
  vi.spyOn(window, "open").mockImplementation(() => null);
});

afterEach(() => {
  vi.restoreAllMocks();
  mocks.getClaudeOAuthStatus.mockReset();
  mocks.startOAuth.mockReset();
  mocks.completeOAuth.mockReset();
});

describe("ClaudeAuthBanner", () => {
  it("renders nothing while the chain is healthy", async () => {
    mocks.getClaudeOAuthStatus.mockResolvedValue(status("ok"));

    renderWithProviders(<ClaudeAuthBanner />);

    await waitFor(() => expect(mocks.getClaudeOAuthStatus).toHaveBeenCalled());
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("stays hidden on installs that never logged in", async () => {
    // A red banner for a provider nobody configured would be noise.
    mocks.getClaudeOAuthStatus.mockResolvedValue(status("missing"));

    renderWithProviders(<ClaudeAuthBanner />);

    await waitFor(() => expect(mocks.getClaudeOAuthStatus).toHaveBeenCalled());
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("warns, not alarms, while copaw runs on a borrowed token", async () => {
    mocks.getClaudeOAuthStatus.mockResolvedValue(status("borrowed"));

    renderWithProviders(<ClaudeAuthBanner />);

    const alert = await screen.findByRole("alert");
    expect(alert.closest(".ant-alert")?.className).toContain(
      "ant-alert-warning",
    );
  });

  it("warns ahead of a long-lived token running out, with days left", async () => {
    // A one-year token never refreshes; the calendar is the only warning.
    mocks.getClaudeOAuthStatus.mockResolvedValue(
      status("expiring", 10 * 86400 - 60),
    );

    renderWithProviders(<ClaudeAuthBanner />);

    const alert = await screen.findByRole("alert");
    expect(alert.closest(".ant-alert")?.className).toContain(
      "ant-alert-warning",
    );
    expect(alert.textContent).toContain("10 days");
    expect(screen.getByRole("button", { name: "Log in again" })).toBeTruthy();
  });

  it("raises an error banner when there is nothing left to borrow", async () => {
    // This is the state that surfaces as "Internal error" in channels.
    mocks.getClaudeOAuthStatus.mockResolvedValue(status("expired"));

    renderWithProviders(<ClaudeAuthBanner />);

    const alert = await screen.findByRole("alert");
    expect(alert.closest(".ant-alert")?.className).toContain("ant-alert-error");
  });

  it("completes a pasted-code login and clears the banner", async () => {
    const user = userEvent.setup();
    mocks.getClaudeOAuthStatus
      .mockResolvedValueOnce(status("expired"))
      .mockResolvedValue(status("ok"));
    mocks.startOAuth.mockResolvedValue({
      authorize_url: "https://claude.ai/oauth/authorize?x=1",
      state: "THE-STATE",
      flow_type: "manual_code",
    });
    mocks.completeOAuth.mockResolvedValue({ status: "completed" });

    renderWithProviders(<ClaudeAuthBanner />);
    await user.click(
      await screen.findByRole("button", { name: "Log in again" }),
    );
    await user.click(
      await screen.findByRole("button", { name: "Open Claude login page" }),
    );
    await user.type(
      await screen.findByPlaceholderText("Paste the code here"),
      "THE-CODE#THE-STATE",
    );
    await user.click(screen.getByRole("button", { name: "Finish login" }));

    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
    expect(mocks.startOAuth).toHaveBeenCalledWith("claude-oauth");
    expect(window.open).toHaveBeenCalledWith(
      "https://claude.ai/oauth/authorize?x=1",
      "_blank",
      "noopener,noreferrer",
    );
    expect(mocks.completeOAuth).toHaveBeenCalledWith(
      "claude-oauth",
      "THE-STATE",
      "THE-CODE#THE-STATE",
    );
  });

  it("keeps the login open and says why when the exchange fails", async () => {
    const user = userEvent.setup();
    mocks.getClaudeOAuthStatus.mockResolvedValue(status("expired"));
    mocks.startOAuth.mockResolvedValue({
      authorize_url: "https://claude.ai/oauth/authorize?x=1",
      state: "THE-STATE",
      flow_type: "manual_code",
    });
    mocks.completeOAuth.mockRejectedValue(
      new Error("Authorization failed: invalid_grant"),
    );

    renderWithProviders(<ClaudeAuthBanner />);
    await user.click(
      await screen.findByRole("button", { name: "Log in again" }),
    );
    await user.click(
      await screen.findByRole("button", { name: "Open Claude login page" }),
    );
    await user.type(
      await screen.findByPlaceholderText("Paste the code here"),
      "BAD",
    );
    await user.click(screen.getByRole("button", { name: "Finish login" }));

    expect(
      await screen.findByText("Authorization failed: invalid_grant"),
    ).toBeTruthy();
    expect(screen.getByPlaceholderText("Paste the code here")).toBeTruthy();
  });
});
