/**
 * Clean-room voice stop-phrase matcher & Chinese UI copy normalizer for MySky.
 */

const ZH_IMMEDIATE_STOP_UNITS = [
  "停止执行",
  "停止操作",
  "停止任务",
  "全部停止",
  "停下来",
  "停一下",
  "停下",
  "停手",
  "停住",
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
export function humanizeNoticeText(raw: string): string {
  const text = (raw || "").trim();
  if (!text) return "";
  if (/^noop$/i.test(text)) return "当前无需操作";
  if (/^(?:noop_settled|duplex_silent_gate)$/i.test(text)) return "画面已稳定，操作完成";
  if (/^done$/i.test(text)) return "已完成";
  if (/^max_steps_reached$/i.test(text)) return "已达到最大执行步数，任务已停止。";
  if (/^human pointer takeover detected/i.test(text)) return "检测到你移动了鼠标，已自动暂停并交还控制权。";
  if (/loop guard triggered|repeated identical clicks|repeated click/i.test(text)) {
    return "画面未变化，已自动停止重复点击。";
  }
  const protectedMatch = text.match(/foreground window\s*'(.+?)'\s*is protected|protected foreground window\s*'(.+?)'/i);
  if (protectedMatch) {
    return `前台窗口「${protectedMatch[1] || protectedMatch[2] || "受保护应用"}」受保护，已暂停操作。`;
  }
  const riskyKeyMatch = text.match(/^risky hotkey\s+(.+)$/i);
  if (riskyKeyMatch) return `检测到高风险快捷键（${riskyKeyMatch[1].trim()}），需要确认后执行。`;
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
