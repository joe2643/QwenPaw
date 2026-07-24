import React, { useEffect, useState } from "react";
import { Tooltip } from "antd";
import { IconButton } from "@agentscope-ai/design";
import { useTranslation } from "react-i18next";
import { planApi } from "../../api/modules/plan";
import PlanPanel from "./index";

/**
 * Self-contained entry point for the plan drawer.
 *
 * The pre-2.0 console threaded a `planEnabled` boolean from
 * `pages/Chat/index.tsx` down through `ChatActionGroup`. That file has
 * been heavily rewritten since, so the flag is resolved here instead:
 * the component asks `/plan/config` once and renders nothing when plan
 * mode is disabled. Hosts only need to drop `<PlanAction />` in.
 */
const PlanIcon: React.FC = () => (
  <svg
    viewBox="0 0 1024 1024"
    width="1em"
    height="1em"
    fill="currentColor"
    aria-hidden="true"
  >
    <path d="M320 192h384a32 32 0 0 1 32 32v32h64a64 64 0 0 1 64 64v512a64 64 0 0 1-64 64H224a64 64 0 0 1-64-64V320a64 64 0 0 1 64-64h64v-32a32 32 0 0 1 32-32z m0 128h384v-64H320v64z m-32 160h64v64h-64v-64z m128 0h320v64H416v-64z m-128 160h64v64h-64v-64z m128 0h320v64H416v-64z" />
  </svg>
);

const PlanAction: React.FC = () => {
  const { t } = useTranslation();
  const [enabled, setEnabled] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let cancelled = false;
    planApi
      .getPlanConfig()
      .then((cfg) => {
        if (!cancelled) setEnabled(Boolean(cfg?.enabled));
      })
      .catch(() => {
        // Plan mode unavailable (older backend / request failed) — stay hidden.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (!enabled) return null;

  return (
    <>
      <Tooltip title={t("plan.title", "Plan")} mouseEnterDelay={0.5}>
        <IconButton
          bordered={false}
          icon={<PlanIcon />}
          onClick={() => setOpen(true)}
        />
      </Tooltip>
      <PlanPanel open={open} onClose={() => setOpen(false)} />
    </>
  );
};

export default PlanAction;
