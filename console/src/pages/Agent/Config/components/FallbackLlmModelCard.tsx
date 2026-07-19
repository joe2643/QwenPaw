import { useEffect, useMemo, useState } from "react";
import { Alert, Button, Card, Select } from "@agentscope-ai/design";
import { useTranslation } from "react-i18next";
import api from "../../../../api";
import type { FallbackLlmModel } from "../../../../api/modules/agent";
import type { ModelInfo, ProviderInfo } from "../../../../api/types";
import { useAppMessage } from "../../../../hooks/useAppMessage";
import styles from "../index.module.less";

interface LlmModelOption {
  providerId: string;
  providerName: string;
  modelId: string;
  modelName: string;
}

/** Flatten every provider's chat models into one grouped list.  No
 *  capability filter here — any configured chat model is a valid
 *  failover target; whether it's a GOOD one is the operator's call. */
function llmOptions(providers: ProviderInfo[]): LlmModelOption[] {
  const out: LlmModelOption[] = [];
  for (const p of providers) {
    const all: ModelInfo[] = [...(p.models || []), ...(p.extra_models || [])];
    for (const m of all) {
      out.push({
        providerId: p.id,
        providerName: p.name,
        modelId: m.id,
        modelName: m.name || m.id,
      });
    }
  }
  return out;
}

function optionValue(v: LlmModelOption): string {
  return `${v.providerId}::${v.modelId}`;
}

function parseOptionValue(
  value: string,
): { providerId: string; modelId: string } | null {
  const idx = value.indexOf("::");
  if (idx < 0) return null;
  return {
    providerId: value.slice(0, idx),
    modelId: value.slice(idx + 2),
  };
}

export function FallbackLlmModelCard() {
  const { t } = useTranslation();
  const { message } = useAppMessage();
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [options, setOptions] = useState<LlmModelOption[]>([]);
  const [current, setCurrent] = useState<FallbackLlmModel>({
    provider_id: null,
    model: null,
  });

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const [providers, slot] = await Promise.all([
          api.listProviders(),
          api.getFallbackLlmModel(),
        ]);
        if (cancelled) return;
        setOptions(llmOptions(providers));
        setCurrent(slot);
      } catch (err) {
        if (cancelled) return;
        const msg =
          err instanceof Error
            ? err.message
            : "Failed to load fallback LLM model";
        message.error(msg);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [message]);

  const selectValue = useMemo(() => {
    if (!current.provider_id || !current.model) return undefined;
    return `${current.provider_id}::${current.model}`;
  }, [current]);

  const selectOptions = useMemo(() => {
    const byProvider = new Map<string, LlmModelOption[]>();
    for (const opt of options) {
      const list = byProvider.get(opt.providerName) || [];
      list.push(opt);
      byProvider.set(opt.providerName, list);
    }
    return Array.from(byProvider.entries()).map(([label, items]) => ({
      label,
      options: items.map((o) => ({
        label: o.modelName,
        value: optionValue(o),
      })),
    }));
  }, [options]);

  const handleChange = async (value: string | undefined) => {
    const next: FallbackLlmModel = value
      ? (() => {
          const parsed = parseOptionValue(value);
          return parsed
            ? { provider_id: parsed.providerId, model: parsed.modelId }
            : { provider_id: null, model: null };
        })()
      : { provider_id: null, model: null };

    setSaving(true);
    try {
      const saved = await api.updateFallbackLlmModel(next);
      setCurrent(saved);
      message.success(
        saved.provider_id && saved.model
          ? `Fallback LLM → ${saved.provider_id}/${saved.model}`
          : "Fallback LLM cleared",
      );
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Failed to save fallback LLM model";
      message.error(msg);
    } finally {
      setSaving(false);
    }
  };

  return (
    <Card
      className={styles.formCard}
      title={t("agentConfig.fallbackLlmModelTitle", "Fallback LLM")}
    >
      <Alert
        type="info"
        showIcon
        message={t(
          "agentConfig.fallbackLlmModelHint",
          "Full failover: when the active model still errors after its " +
            "retry budget (provider outage, sustained 5xx), the agent " +
            "switches to this model mid-turn and continues. Pick a model " +
            "on a DIFFERENT provider so one outage can't take out both.",
        )}
        style={{ marginBottom: 16 }}
      />

      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <Select
          allowClear
          loading={loading || saving}
          disabled={loading}
          style={{ flex: 1, maxWidth: 420 }}
          placeholder={
            options.length === 0
              ? "(no models configured)"
              : "(none — errors surface after retries)"
          }
          value={selectValue}
          onChange={(v) => handleChange(typeof v === "string" ? v : undefined)}
          options={selectOptions}
        />
        {current.provider_id && current.model && (
          <Button
            size="small"
            danger
            disabled={saving}
            onClick={() => handleChange(undefined)}
          >
            Clear
          </Button>
        )}
      </div>
    </Card>
  );
}
