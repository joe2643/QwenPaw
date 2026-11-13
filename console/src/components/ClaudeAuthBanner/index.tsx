import { useCallback, useEffect, useState } from "react";
import { Alert, Button } from "antd";
import { useTranslation } from "react-i18next";
import { providerApi } from "@/api/modules/provider";
import type { ClaudeOAuthStatus } from "@/api/types/provider";
import { ClaudeLoginModal } from "./ClaudeLoginModal";

// The keepalive notices a dead chain within hours; a minute of polling is
// plenty to surface it without adding load.
const DEFAULT_POLL_MS = 60_000;

interface ClaudeAuthBannerProps {
  pollMs?: number;
}

/**
 * App-wide warning for a dead Claude OAuth refresh chain.
 *
 * Hidden when healthy and when claude-oauth was never set up; a warning
 * when a one-year token is about to lapse or while copaw limps along on
 * the CLI's borrowed token; an error once there is nothing left to borrow
 * and agent replies are failing.
 */
export default function ClaudeAuthBanner({
  pollMs = DEFAULT_POLL_MS,
}: ClaudeAuthBannerProps) {
  const { t } = useTranslation();
  const [status, setStatus] = useState<ClaudeOAuthStatus | null>(null);
  const [loginOpen, setLoginOpen] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setStatus(await providerApi.getClaudeOAuthStatus());
    } catch {
      // A failed poll is not evidence of a dead login; keep what we had.
    }
  }, []);

  useEffect(() => {
    void refresh();
    const id = window.setInterval(() => void refresh(), pollMs);
    return () => window.clearInterval(id);
  }, [refresh, pollMs]);

  const state = status?.state;
  const visible =
    state === "expiring" ||
    state === "borrowed" ||
    state === "expired" ||
    state === "error";
  const warningOnly = state === "expiring" || state === "borrowed";
  const daysLeft = Math.max(1, Math.ceil((status?.expires_in_s ?? 0) / 86400));

  let title: string;
  if (state === "expiring") {
    title = t(
      "claudeAuth.expiringTitle",
      "Claude login expires in {{days}} days",
      { days: daysLeft },
    );
  } else if (state === "borrowed") {
    title = t(
      "claudeAuth.borrowedTitle",
      "Claude login expired — running on a borrowed token",
    );
  } else {
    title = t(
      "claudeAuth.expiredTitle",
      "Claude login expired — Claude model calls are failing",
    );
  }

  return (
    <>
      {visible && (
        <Alert
          banner
          showIcon
          type={warningOnly ? "warning" : "error"}
          message={title}
          description={status?.error ?? undefined}
          action={
            <Button
              size="small"
              type="primary"
              onClick={() => setLoginOpen(true)}
            >
              {t("claudeAuth.loginAgain", "Log in again")}
            </Button>
          }
        />
      )}
      <ClaudeLoginModal
        open={loginOpen}
        onClose={() => setLoginOpen(false)}
        onSuccess={() => {
          setLoginOpen(false);
          void refresh();
        }}
      />
    </>
  );
}
