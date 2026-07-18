import { request } from "../request";

export type SameSessionMode = "parallel" | "steer";

export interface SteerConfig {
  mode: SameSessionMode;
  parallel_max_runs: number;
}

export const steerApi = {
  /** Read the active agent's same-session steer config. */
  getConfig: () => request<SteerConfig>("/config/steer"),

  /** Save + hot-reload the active agent's same-session steer config. */
  updateConfig: (data: Partial<SteerConfig>) =>
    request<SteerConfig>("/config/steer", {
      method: "PUT",
      body: JSON.stringify(data),
    }),
};
