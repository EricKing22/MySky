/**
 * Clean-room voice stop-phrase matcher & Chinese UI copy normalizer for MySky.
 */

export const BARGE_IN_VOICE_HINT = "已暂停，请直接说要改什么…";
export const BARGE_IN_DRAFT_HINT = "已暂停，改好后按回车发送";
export const STEER_SENT_TOAST = "已发送新指令";
export const STEER_APPLIED_TOAST = "已按新指令调整";

const ZH_IMMEDIATE_STOP_UNITS = [
  "停止执行",
  "停止操作",
  "停止任务",
  "全部停止",
  "停下来",
  "停手",
  "停停停",
  "停停",
  "不要操作了",
  "不要操作",
  "别操作了",
  "别操作",
  "不要点了",
  "不要点",
  "别点了",
  "别点",
  "不要动",
  "别动",
];
const ZH_IMMEDIATE_STOP_SET = new Set(ZH_IMMEDIATE_STOP_UNITS);

const ZH_FINAL_STOP_UNITS = [
  ...ZH_IMMEDIATE_STOP_UNITS,
  // Common Chinese steering openers ("停一下，别往下滚了…"): barge-in already pauses
  // execution at speech onset, so wait for final transcript before aborting the session.
  "停一下",
  "停下",
  "停住",
  "停止",
  "停",
  "暂停执行",
  "暂停操作",
  "暂停任务",
  "暂停一下",
  "暂停",
  "取消执行",
  "取消操作",
  "取消任务",
  "取消",
  "算了",
  "哦不对",
  "不对",
];

const EN_IMMEDIATE_STOP_SET = new Set(["stop now", "stop it", "abort", "halt", "please stop"]);
const EN_FINAL_STOP_SET = new Set([
  ...EN_IMMEDIATE_STOP_SET,
  "stop",
  "cancel",
  "cancel it",
  "cancel that",
  "pause",
]);

const SINGLE_CHAR_DIRECTIONS = new Set(["上", "下", "左", "右"]);

function decomposeZhStopClause(clause: string): string[] | null {
  let rest = clause
    .replace(/^(?:请|先|快|赶紧|马上|立刻)+/, "")
    .replace(/[吧呀啊啦呢咯哦]+$/, "");
  if (!rest) return null;
  const units: string[] = [];
  while (rest.length > 0) {
    rest = rest.replace(/^(?:请|先|快|赶紧|马上|立刻)+/, "");
    const hit = ZH_FINAL_STOP_UNITS.find((u) => rest.startsWith(u));
    if (!hit) return null;
    units.push(hit);
    rest = rest.slice(hit.length).replace(/^[了吧呀啊啦呢咯哦]+/, "");
  }
  return units.length > 0 ? units : null;
}

/**
 * Detect standalone or punctuated multi-clause emergency stop phrases.
 *
 * When `partial` is true, only unambiguous interrupt cores match so normal
 * commands like "帮我取消点赞" or "暂停一下视频" never falsely abort mid-speech.
 */
export function isEmergencyStopUtterance(raw: string, opts?: { partial?: boolean }): boolean {
  const cleaned = (raw || "")
    .trim()
    .toLowerCase()
    .replace(/^[，,。.！!？?、；;\s]+|[，,。.！!？?、；;\s]+$/g, "");
  if (!cleaned) return false;
  const partial = Boolean(opts?.partial);

  const zhClauses = cleaned.split(/[，,。.！!？?、；;\s]+/).filter(Boolean);
  if (zhClauses.length > 0) {
    const collected: string[] = [];
    let allMatched = true;
    for (const clause of zhClauses) {
      const units = decomposeZhStopClause(clause);
      if (!units) {
        allMatched = false;
        break;
      }
      collected.push(...units);
    }
    if (allMatched && collected.length > 0) {
      return partial ? collected.some((u) => ZH_IMMEDIATE_STOP_SET.has(u)) : true;
    }
  }

  const enClauses = cleaned
    .split(/[!.,?;]+/)
    .map((c) => c.replace(/\s+/g, " ").trim())
    .filter(Boolean);
  if (enClauses.length > 0 && enClauses.every((c) => EN_FINAL_STOP_SET.has(c))) {
    return partial ? enClauses.some((c) => EN_IMMEDIATE_STOP_SET.has(c)) : true;
  }
  return false;
}

export function isIdleVoiceNoise(raw: string): boolean {
  const cleaned = (raw || "")
    .trim()
    .toLowerCase()
    .replace(/^[，,。.！!？?、；;\s]+|[，,。.！!？?、；;\s]+$/g, "");
  if (!cleaned) return true;
  if (SINGLE_CHAR_DIRECTIONS.has(cleaned)) return false;
  if (cleaned.length <= 1) return true;
  return /^(.)\1{2,}$/.test(cleaned);
}

/**
 * Translate technical protocol/safety phrases into concise Chinese UI copy.
 */
export function humanizeNoticeText(
  raw: string,
  opts?: { ok?: boolean; kind?: string },
): string {
  const text = (raw || "").trim();
  if (!text) return "";
  const speculativeMatch = text.match(/^边说边动\s*·\s*(.+)$/);
  if (speculativeMatch) {
    const inner = humanizeNoticeText(speculativeMatch[1], opts);
    return inner ? `边说边动 · ${inner}` : text;
  }
  const isErrorNotice = opts?.ok === false || opts?.kind === "error";
  if (/^noop$/i.test(text)) {
    return isErrorNotice
      ? "模型未返回可执行操作，任务未完成，请重试或换种说法。"
      : "当前无需操作";
  }
  if (/^(?:duplex_silent_no_progress|noop_without_progress)$/i.test(text)) {
    return "模型未返回可执行操作，任务未完成，请重试或换种说法。";
  }
  if (/^wait_without_progress$/i.test(text)) {
    return "画面持续无变化，已自动停止等待。";
  }
  if (/^(?:noop_settled|wait_settled|duplex_silent_gate)$/i.test(text)) {
    return isErrorNotice
      ? "模型未返回可执行操作，任务未完成，请重试或换种说法。"
      : "画面已稳定，操作完成";
  }
  if (/^(?:done|completed)$/i.test(text)) {
    return isErrorNotice ? "任务未完成，请调整指令或画面后重试。" : "已完成";
  }
  if (/^max_steps_reached$/i.test(text)) return "已达到最大执行步数，任务已停止。";
  if (/^human pointer takeover detected/i.test(text)) return "检测到你移动了鼠标，已自动暂停并交还控制权。";
  if (/\brepeated_scroll_no_progress\b/i.test(text)) {
    return "页面已滚动到底或顶部，画面无变化。";
  }
  if (/loop guard triggered:\s*repeated type_text\b/i.test(text)) {
    return "检测到连续重复输入相同内容，已自动停止。";
  }
  if (/loop guard triggered:\s*repeated scroll\b/i.test(text)) {
    return "画面未变化，已自动停止重复滚动。";
  }
  if (/loop guard triggered:\s*repeated annotate\b/i.test(text)) {
    return "画面未变化，已自动停止重复标注。";
  }
  if (/loop guard triggered:\s*repeated hotkey\b/i.test(text)) {
    return "画面未变化，已自动停止重复快捷键。";
  }
  if (/loop guard triggered|repeated identical clicks|repeated click/i.test(text)) {
    return "画面未变化，已自动停止重复点击。";
  }
  if (/^app_not_found\b/i.test(text)) {
    return "未找到对应桌面应用，请确认应用已安装或改用网页地址。";
  }
  const protectedMatch = text.match(/foreground window\s*'(.+?)'\s*is protected|protected foreground window\s*'(.+?)'/i);
  if (protectedMatch) {
    return `前台窗口「${protectedMatch[1] || protectedMatch[2] || "受保护应用"}」受保护，已暂停操作。`;
  }
  if (/^blocked:\s*protected foreground window\b/i.test(text)) {
    return "当前前台窗口受保护，已暂停操作。";
  }
  if (/^blocked:\s*unable to verify foreground window\b/i.test(text)) {
    return "无法确认当前前台窗口，请先切回目标应用后重试。";
  }
  if (/^blocked:\s*foreground window identity unavailable\b/i.test(text)) {
    return "无法获取前台窗口标识，已暂停本次操作。";
  }
  if (/^blocked:\s*foreground title changed\b/i.test(text)) {
    return "前台窗口标题发生变化，已重新确认界面。";
  }
  if (/^blocked:\s*foreground window changed\b/i.test(text)) {
    return "检测到前台窗口已切换，已暂停本次操作。";
  }
  if (/^blocked:\s*foreground window outside target display\b/i.test(text)) {
    return "当前前台窗口不在目标屏幕内，已暂停本次操作。";
  }
  const ptrMoveMatch = text.match(/^blocked:\s*pointer moved\s+(\d+)\s*px\b/i);
  if (ptrMoveMatch) {
    return `检测到鼠标移动（${ptrMoveMatch[1]}px），已自动暂停并交还控制权。`;
  }
  if (/^blocked:\s*stale pre-dispatch desktop sample\b/i.test(text)) {
    return "桌面状态采样超时，已暂停本次操作，请重试。";
  }
  if (/^blocked:\s*clipboard\b/i.test(text)) {
    return "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。";
  }
  if (/^blocked:\s*macOS Quartz Unicode input unavailable\b/i.test(text)) {
    return "当前环境不支持 macOS 原生文字输入，已暂停本次操作。";
  }
  if (/^blocked:\s*(?:display bounds query failed|action preparation failed|macOS\b)/i.test(text)) {
    return "桌面执行前检查失败，请确认目标窗口和权限后重试。";
  }
  const riskyKeyMatch = text.match(/^risky hotkey\s+(.+)$/i);
  if (riskyKeyMatch) return `检测到高风险快捷键（${riskyKeyMatch[1].trim()}），需要确认后执行。`;
  if (/^model-flagged destructive\b/i.test(text)) {
    return "模型判定该操作存在破坏性风险，需要确认后执行。";
  }
  if (/^potentially destructive text\b/i.test(text)) return "检测到高风险命令输入，需要确认后执行。";
  if (/^user denied risky action:/i.test(text)) return "已拒绝执行高风险操作。";
  if (/^guide mode\b/i.test(text)) return "当前为仅标注指导模式，未执行物理操作。";
  if (/^gateway_error:/i.test(text)) {
    return `网关异常：${text.replace(/^gateway_error:\s*/i, "")}`;
  }

  const labeledAction = text.match(
    /^(double_click|right_click|click)\s*\((\d+,\s*\d+)\)\s*(?:—|-)\s*(.+)$/i,
  );
  if (labeledAction) {
    const kind = labeledAction[1].toLowerCase();
    const verb = kind === "double_click" ? "双击" : kind === "right_click" ? "右键点击" : "点击";
    return `${verb}「${labeledAction[3].trim()}」(${labeledAction[2]})`;
  }
  const labeledNoCoord = text.match(/^(double_click|right_click|click)\s*(?:—|-)\s*(.+)$/i);
  if (labeledNoCoord) {
    const kind = labeledNoCoord[1].toLowerCase();
    const verb = kind === "double_click" ? "双击" : kind === "right_click" ? "右键点击" : "点击";
    return `${verb}「${labeledNoCoord[2].trim()}」`;
  }
  const coordAction = text.match(/^(double_click|right_click|click)\s*\((\d+),\s*(\d+)\)$/i);
  if (coordAction) {
    const kind = coordAction[1].toLowerCase();
    const verb = kind === "double_click" ? "双击" : kind === "right_click" ? "右键点击" : "点击";
    return `${verb} (${coordAction[2]}, ${coordAction[3]})`;
  }
  const dragAction = text.match(/^drag\s*\((\d+,\s*\d+)\)\s*->\s*\((\d+,\s*\d+)\)$/i);
  if (dragAction) {
    return `拖动 (${dragAction[1]}) → (${dragAction[2]})`;
  }
  const structuredType = text.match(/^type_text\s*\((replace\s+)?(\d+)\s+chars\):\s*(.+)$/i);
  if (structuredType) {
    const prefix = structuredType[1] ? "替换输入" : "输入";
    return `${prefix}（${structuredType[2]} 字符）：${structuredType[3].trim()}`;
  }
  const typeAction = text.match(/^type_text\s+(.+)$/i);
  if (typeAction) return `输入「${typeAction[1].trim()}」`;
  const openAction = text.match(/^open_app\s+(.+)$/i);
  if (openAction) return `打开应用「${openAction[1].trim()}」`;
  const hotkeyAction = text.match(/^hotkey\s+(.+)$/i);
  if (hotkeyAction) return `按键 ${hotkeyAction[1].trim()}`;
  if (/^scroll\b/i.test(text)) return "滚动页面";
  if (/^wait\b/i.test(text)) return "等待界面稳定";
  return text;
}

/**
 * Translate backend gateway-probe error strings into concise Chinese UI messages.
 */
export function humanizeProbeError(raw: string): string {
  const text = (raw || "").trim();
  if (!text) return "连接失败，请检查服务状态。";
  if (/^gateway connection refused or unreachable$/i.test(text)) {
    return "无法连接到网关服务，请确认网关已启动且地址正确。";
  }
  if (/^gateway probe timed out$/i.test(text)) {
    return "网关探测超时，请检查服务状态或网络连接。";
  }
  if (/^invalid_health_payload$/i.test(text)) {
    return "网关健康检查响应格式无效，请确认地址指向 MySky 网关。";
  }
  if (/^failed to fetch$/i.test(text) || /networkerror/i.test(text)) {
    return "无法连接本地控制服务或网关，请检查服务是否已启动。";
  }
  if (/^unsupported gateway url scheme\b/i.test(text)) {
    return "网关地址协议不受支持，仅支持 ws://、wss://、http:// 或 https://。";
  }
  if (/^gateway url must include a hostname$/i.test(text)) {
    return "网关地址缺少主机名，请填写完整地址。";
  }
  if (/^gateway url (?:contains an invalid port|port out of range)$/i.test(text)) {
    return "网关地址端口号无效（范围 1–65535）。";
  }
  if (/^gateway url must be a non-empty url/i.test(text)) {
    return "网关地址不能为空，且不能包含空格或控制字符。";
  }
  if (/^gateway url is malformed$/i.test(text) || /^invalid ipv6 url$/i.test(text)) {
    return "网关地址格式无效，请检查协议、IPv6 方括号及端口写法。";
  }
  if (/^gateway url (?:query )?must not contain/i.test(text)) {
    return "网关地址中不允许包含账号密码或凭据参数，请在下方令牌栏单独填写。";
  }
  if (/^gateway_url is required when supplying gateway_auth_token$/i.test(text)) {
    return "填写鉴权令牌时必须同时提供网关地址。";
  }
  const httpErr = text.match(/^gateway HTTP error \(([^)]+)\)$/i);
  if (httpErr) {
    return `网关请求异常（${httpErr[1].trim()}），请检查服务配置。`;
  }
  const httpStatus = text.match(/^(?:gateway returned\s+)?HTTP\s+(\d+)$/i);
  if (httpStatus) {
    return `网关返回 HTTP ${httpStatus[1]}，请检查地址与鉴权配置。`;
  }
  const probeFailed = text.match(/^probe failed \(([^)]+)\)$/i);
  if (probeFailed) {
    return `连接探测失败（${probeFailed[1].trim()}），请检查网关地址。`;
  }
  return text;
}
