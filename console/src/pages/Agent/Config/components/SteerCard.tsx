import { useState, useEffect, useCallback } from "react";
import { Card, Switch } from "@agentscope-ai/design";
import { Typography, Descriptions, Spin, InputNumber } from "antd";
import { ThunderboltOutlined } from "@ant-design/icons";
import { useTranslation } from "react-i18next";
import { steerApi, type SteerConfig } from "@/api/modules/steer";
import styles from "../index.module.less";

const { Text } = Typography;

const DEFAULT_CONFIG: SteerConfig = {
  mode: "parallel",
  parallel_max_runs: 3,
};

export function SteerCard() {
  const { t } = useTranslation();
  const [config, setConfig] = useState<SteerConfig | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);

  const loadConfig = useCallback(async () => {
    try {
      setLoading(true);
      const data = await steerApi.getConfig();
      setConfig(data);
    } catch {
      setConfig({ ...DEFAULT_CONFIG });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadConfig();
  }, [loadConfig]);

  // Optimistic update: state flips immediately, server validates and
  // returns the canonical config; we revert on failure to keep UI
  // honest about what's actually persisted.
  const update = async (patch: Partial<SteerConfig>) => {
    if (!config) return;
    const next = { ...config, ...patch };
    setConfig(next);
    setSaving(true);
    try {
      const result = await steerApi.updateConfig(next);
      setConfig(result);
    } catch {
      loadConfig();
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <Card
        className={styles.formCard}
        title={t("agentConfig.steer.title")}
        style={{ marginTop: 16 }}
      >
        <Spin />
      </Card>
    );
  }

  return (
    <Card
      className={styles.formCard}
      title={
        <>
          <ThunderboltOutlined style={{ marginRight: 8 }} />
          {t("agentConfig.steer.title")}
        </>
      }
      style={{ marginTop: 16 }}
      extra={saving ? <Text type="secondary">saving...</Text> : null}
    >
      <Descriptions column={1} size="small" style={{ marginBottom: 0 }}>
        <Descriptions.Item label={t("agentConfig.steer.enabled")}>
          <Switch
            size="small"
            checked={config?.mode === "steer"}
            onChange={(v) => update({ mode: v ? "steer" : "parallel" })}
          />
          <Text type="secondary" style={{ marginLeft: 8, fontSize: 12 }}>
            {t("agentConfig.steer.enabledDesc")}
          </Text>
        </Descriptions.Item>

        {config?.mode !== "steer" && (
          <Descriptions.Item label={t("agentConfig.steer.parallelMaxRuns")}>
            <InputNumber
              size="small"
              min={1}
              value={config?.parallel_max_runs ?? 3}
              onChange={(v) =>
                v != null && update({ parallel_max_runs: Number(v) })
              }
            />
            <Text type="secondary" style={{ marginLeft: 8, fontSize: 12 }}>
              {t("agentConfig.steer.parallelMaxRunsDesc")}
            </Text>
          </Descriptions.Item>
        )}
      </Descriptions>
    </Card>
  );
}
