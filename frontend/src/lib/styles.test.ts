import { describe, expect, it } from "vitest";

import studio from "../pages/ChangeStudio.tsx?raw";

// index.css defines `.field` for form controls and no `.input`. A class that does not exist renders as unstyled HTML
// and no compiler or type checker notices, so the page's control classes are pinned here.
describe("Change Studio form controls", () => {
  const tokens = [...studio.matchAll(/className="([^"]*)"/g)].flatMap((m) => m[1].split(/\s+/));

  it("uses the defined .field class and never the nonexistent .input", () => {
    expect(tokens).not.toContain("input");
    expect(tokens.filter((t) => t === "field").length).toBeGreaterThanOrEqual(3); // two selects and the threshold box
  });
});
