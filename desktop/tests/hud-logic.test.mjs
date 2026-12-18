import test from "node:test";
import assert from "node:assert/strict";

import { humanizeNoticeText, isEmergencyStopUtterance, isIdleVoiceNoise } from "../src/shared/copy.ts";
import {
  buildUiAuthHeaders,
  buildWsProtocols,
  UI_TOKEN_HEADER,
  WS_SUBPROTOCOL,
  WS_TICKET_PREFIX,
} from "../src/shared/client.ts";

test("isEmergencyStopUtterance distinguishes standalone stops from normal commands", () => {
  assert.equal(isEmergencyStopUtterance("停下"), true);
  assert.equal(isEmergencyStopUtterance("快停下来！"), true);
  assert.equal(isEmergencyStopUtterance("别操作了，停一下"), true);
  assert.equal(isEmergencyStopUtterance("stop"), true);
  assert.equal(isEmergencyStopUtterance("STOP now!"), true);
  assert.equal(isEmergencyStopUtterance("取消"), true);

  // Mid-speech partial mode must not false-trigger on ambiguous words like "取消" or "暂停"
  assert.equal(isEmergencyStopUtterance("取消", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("暂停", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停下来", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("stop now", { partial: true }), true);

  // Normal desktop commands containing stop words must not be hijacked
  assert.equal(isEmergencyStopUtterance("帮我取消这个订单"), false);
  assert.equal(isEmergencyStopUtterance("暂停一下视频"), false);
  assert.equal(isEmergencyStopUtterance("打开设置"), false);
});

test("isIdleVoiceNoise filters single filler syllables while preserving directions", () => {
  assert.equal(isIdleVoiceNoise(""), true);
  assert.equal(isIdleVoiceNoise("嗯"), true);
  assert.equal(isIdleVoiceNoise("哈哈哈"), true);
  assert.equal(isIdleVoiceNoise("下"), false);
  assert.equal(isIdleVoiceNoise("打开微信"), false);
});

test("humanizeNoticeText converts technical protocol phrases and preserves coordinates", () => {
  assert.equal(
    humanizeNoticeText("Human pointer takeover detected; yielding control"),
    "检测到你移动了鼠标，已自动暂停并交还控制权。",
  );
  assert.equal(
    humanizeNoticeText("Foreground window '1Password' is protected"),
    "前台窗口「1Password」受保护，已暂停操作。",
  );
  assert.equal(humanizeNoticeText("click (500, 500) — CONFIRM"), "点击「CONFIRM」(500, 500)");
  assert.equal(humanizeNoticeText("hotkey cmd+q"), "按键 cmd+q");
  assert.equal(humanizeNoticeText("risky hotkey cmd+q"), "检测到高风险快捷键（cmd+q），需要确认后执行。");
  assert.equal(
    humanizeNoticeText("type_text (replace 5 chars): 'hello'"),
    "替换输入（5 字符）：'hello'",
  );
});

test("UI auth helpers use headers and Sec-WebSocket-Protocol tickets without query tokens", () => {
  const hdrs = buildUiAuthHeaders("tok-abc", { "Content-Type": "application/json" });
  assert.equal(hdrs[UI_TOKEN_HEADER], "tok-abc");
  assert.equal(hdrs["Content-Type"], "application/json");
  assert.equal(buildUiAuthHeaders("")[UI_TOKEN_HEADER], undefined);

  assert.deepEqual(buildWsProtocols("ticket-123"), [WS_SUBPROTOCOL, `${WS_TICKET_PREFIX}ticket-123`]);
  assert.deepEqual(buildWsProtocols(""), [WS_SUBPROTOCOL]);
  assert.deepEqual(buildWsProtocols(undefined), [WS_SUBPROTOCOL]);
});
