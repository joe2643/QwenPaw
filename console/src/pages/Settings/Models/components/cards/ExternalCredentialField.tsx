import { useTranslation } from "react-i18next";
import styles from "../../index.module.less";

/**
 * Card credential row for providers that authenticate outside the console
 * (claude-oauth, codex-oauth, xai-oauth, claude-acpx, agy-acp). It replaces the inline
 * API-key editor, which would overwrite their sentinel ``api_key``; login
 * status and hints live in the provider settings modal.
 */
export function ExternalCredentialField({
  onConfigure,
}: {
  onConfigure: () => void;
}) {
  const { t } = useTranslation();
  return (
    <div className={styles.groupCardField}>
      <span className={styles.groupCardFieldLabel}>{t("models.apiKey")}</span>
      <div className={styles.groupCardMono}>
        <span>{t("models.notRequired")}</span>
        <button
          type="button"
          className={styles.groupCardChangeBtn}
          onClick={onConfigure}
        >
          {t("models.settings")}
        </button>
      </div>
    </div>
  );
}
