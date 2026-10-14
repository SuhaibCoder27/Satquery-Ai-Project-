import { describe, expect, it } from "vitest";

import { SseBuffer, parseSseBlock } from "./sse";

describe("sse parsing", () => {
  it("parses a block", () => {
    expect(parseSseBlock('event: answer_token\ndata: {"text":"hi"}')).toEqual({
      event: "answer_token",
      data: { text: "hi" },
    });
  });

  it("returns null for malformed data", () => {
    expect(parseSseBlock("event: x\ndata: {nope")).toBeNull();
    expect(parseSseBlock("event: x")).toBeNull();
  });

  it("reassembles events split across chunks", () => {
    const b = new SseBuffer();
    expect(b.push('event: a\ndata: {"n":1}\n')).toEqual([]);
    const out = b.push('\nevent: b\ndata: {"n":2}\n\nevent: c\ndata: {"n"');
    expect(out.map((e) => e.event)).toEqual(["a", "b"]);
    expect(b.push(':3}\n\n').map((e) => e.data)).toEqual([{ n: 3 }]);
  });
});
