import { useState } from "react";
import { Button, Input, Modal, Space, Typography } from "antd";
import { useTranslation } from "react-i18next";
import { providerApi } from "@/api/modules/provider";

const PROVIDER_ID = "claude-oauth";

interface ClaudeLoginModalProps {
  open: boolean;
  onClose: () => void;
  onSuccess: () => void;
}

/**
 * Console-side equivalent of ``claude setup-token``: yields a one-year,
 * inference-only token, so this is needed about once a year.
 *
 * copaw authenticates with Claude Code's public OAuth client, which only
 * redirects to Anthropic's own code-display page — so instead of waiting
 * for a callback, the user opens the authorize page, copies the code it
 * shows, and pastes it back here.
 */
export function ClaudeLoginModal({
  open,
  onClose,
  onSuccess,
}: ClaudeLoginModalProps) {
  const { t } = useTranslation();
  const [state, setState] = useState<string | null>(null);
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const reset = () => {
    setState(null);
    setCode("");
    setError(null);
    setBusy(false);
  };

  const handleClose = () => {
    reset();
    onClose();
  };

  const openLoginPage = async () => {
    setBusy(true);
    setError(null);
    try {
      const started = await providerApi.startOAuth(PROVIDER_ID);
      setState(started.state);
      window.open(started.authorize_url, "_blank", "noopener,noreferrer");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const finishLogin = async () => {
    if (!state || !code.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await providerApi.completeOAuth(PROVIDER_ID, state, code.trim());
      reset();
      onSuccess();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      open={open}
      title={t("claudeAuth.loginTitle", "Log in to Claude")}
      onCancel={handleClose}
      footer={null}
      destroyOnClose
    >
      <Space direction="vertical" size="middle" style={{ width: "100%" }}>
        <Typography.Paragraph style={{ marginBottom: 0 }}>
          {t(
            "claudeAuth.loginStep1",
            "1. Open the Claude login page and approve access. This issues a token valid for one year.",
          )}
        </Typography.Paragraph>
        <Button type="primary" loading={busy && !state} onClick={openLoginPage}>
          {t("claudeAuth.openLoginPage", "Open Claude login page")}
        </Button>

        {state && (
          <>
            <Typography.Paragraph style={{ marginBottom: 0 }}>
              {t(
                "claudeAuth.loginStep2",
                "2. Copy the code Anthropic shows you and paste it below.",
              )}
            </Typography.Paragraph>
            <Input
              value={code}
              onChange={(e) => setCode(e.target.value)}
              onPressEnter={finishLogin}
              placeholder={t(
                "claudeAuth.codePlaceholder",
                "Paste the code here",
              )}
              autoComplete="off"
              spellCheck={false}
            />
            <Button
              type="primary"
              loading={busy}
              disabled={!code.trim()}
              onClick={finishLogin}
            >
              {t("claudeAuth.finishLogin", "Finish login")}
            </Button>
          </>
        )}

        {error && <Typography.Text type="danger">{error}</Typography.Text>}
      </Space>
    </Modal>
  );
}
