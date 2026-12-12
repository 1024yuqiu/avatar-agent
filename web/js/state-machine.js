// 前端状态机（骨架）。
//
// 运行时的权威状态机在这里，第三期实现；本单只定接口与配置来源：
// - 配置：/config/avatar-state-machine.json（与后端参考实现同一份文件）
// - 行为基准：/config/avatar-state-machine.cases.json，第三期实现必须全部跑通
// - 语义：见 docs/architecture.md 第 6 章（驻留顺延、绕过驻留、定时器、起播门控）

export const CONFIG_URL = "/config/avatar-state-machine.json";
export const CASES_URL = "/config/avatar-state-machine.cases.json";

export async function loadStateMachineConfig(url = CONFIG_URL) {
  const resp = await fetch(url, { cache: "no-cache" });
  if (!resp.ok) throw new Error(`状态机配置加载失败：HTTP ${resp.status}`);
  const cfg = await resp.json();
  if (cfg.schema !== "avatar-state-machine") throw new Error("状态机配置 schema 不符");
  return cfg;
}

export class AvatarStateMachine {
  /**
   * @param {object} config   avatar-state-machine.json 的内容
   * @param {() => number} clock  返回毫秒时间戳（播放器用 performance.now）
   */
  constructor(config, clock = () => performance.now()) {
    this.config = config;
    this.clock = clock;
    this.state = config.initial_state;
    this.listeners = new Set();
  }

  /** 订阅状态切换：listener({from, to, event, at}) */
  onTransition(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /**
   * 投递链路事件。返回 {outcome, state, to_state, effective_at_ms, ...}，
   * 字段与后端 DispatchResult 一致。播放器拿到 tts_first_chunk 的结果后按 effective_at_ms 起播。
   */
  dispatch(_event, _target = null) {
    throw new Error("前端状态机第三期实现：语义以 avatar-state-machine.cases.json 为准");
  }
}
