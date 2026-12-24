import { describe, expect, it } from "vitest";

import type { ErrorSpec } from "../api/va";
import { draftOf, specOf } from "./ErrorsEditor";

describe("the errors editor", () => {
  it("saves a spec as it was read: each row's branches too", () => {
    const spec: ErrorSpec = {
      seed: 7,
      magnets: [
        { select: { kinds: ["Quadrupole"], names: ["qf*"], branches: ["bar", "itl"] }, x_offset: 2e-4, y_offset: 0, roll: 5e-4, pitch: 0, yaw: 0, field: 1e-4, cut: 2.5 },
        { select: { kinds: ["Bend"], names: [], branches: [] }, x_offset: 0, y_offset: 0, roll: 1e-3, pitch: 0, yaw: 0, field: 0, cut: 3 },
      ],
      supplies: [{ select: { kinds: ["Bend"], names: [], branches: ["rcs"] }, rms: 1e-5, bandwidth: null, ripple: [{ frequency: 60, amplitude: 5e-6 }] }],
      bpms: { seed: 3, offset_rms: 0.2, gain_rms: 0.01, roll_rms: 0.001, resolution: 0.01, orbit_resolution: 0.001 },
    };
    expect(specOf(draftOf(spec), spec)).toEqual(spec);
  });

  it("reads branches typed as a list", () => {
    const draft = draftOf({ seed: 1, magnets: [{ select: { kinds: ["Quadrupole"] } }], supplies: [] } as unknown as ErrorSpec);
    draft.magnets[0]!.branches = " bar , ltr,";
    expect(specOf(draft, {} as ErrorSpec).magnets![0]!.select!.branches).toEqual(["bar", "ltr"]);
  });
});
