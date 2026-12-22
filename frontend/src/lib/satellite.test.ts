import { describe, expect, test } from "bun:test";
import { adjacentDate, chooseMatrix, fitView, statePill, viewBounds, visibleTiles, zoomAt } from "./satellite";
import type { TileMatrix } from "./satellite";

const matrix: TileMatrix = {
  level: 2,
  top_left_lon: -180,
  top_left_lat: 90,
  matrix_width: 40,
  matrix_height: 20,
  deg_per_px: 9 / 512,
  tile_span_deg: 9,
};

describe("adjacentDate", () => {
  const ranges = [
    { start: "2026-01-01", end: "2026-01-03", period: "P1D" },
    { start: "2026-01-10", end: "2026-01-20", period: "P5D" },
  ];
  test("skips gaps and honours the period", () => {
    expect(adjacentDate(ranges, "2026-01-03", 1)).toBe("2026-01-10");
    expect(adjacentDate(ranges, "2026-01-10", -1)).toBe("2026-01-03");
    expect(adjacentDate(ranges, "2026-01-10", 1)).toBe("2026-01-15");
  });
  test("returns null past either end", () => {
    expect(adjacentDate(ranges, "2026-01-01", -1)).toBeNull();
    expect(adjacentDate(ranges, "2026-01-20", 1)).toBeNull();
  });
});

describe("map math", () => {
  const bbox = { west: 76.45, south: 11.15, east: 76.95, north: 11.55 };
  test("fitView contains the bbox", () => {
    const b = viewBounds(fitView(bbox, 640, 640), 640, 640);
    expect(b.west).toBeLessThan(bbox.west);
    expect(b.east).toBeGreaterThan(bbox.east);
  });
  test("zoomAt keeps the anchor point fixed", () => {
    const v = fitView(bbox, 640, 640);
    const z = zoomAt(v, 0.5, 100, 200, 640, 640);
    expect(z.cx + (100 - 320) * z.dpp).toBeCloseTo(v.cx + (100 - 320) * v.dpp, 9);
    expect(z.cy - (200 - 320) * z.dpp).toBeCloseTo(v.cy - (200 - 320) * v.dpp, 9);
  });
  test("visibleTiles covers the view and respects the cap", () => {
    expect(visibleTiles(matrix, fitView(bbox, 640, 640), 640, 640).length).toBeGreaterThan(0);
    expect(visibleTiles(matrix, { cx: 0, cy: 0, dpp: 0.5 }, 640, 640, 4)).toEqual([]);
  });
  test("chooseMatrix picks the coarsest adequate level", () => {
    const fine = { ...matrix, level: 3, deg_per_px: matrix.deg_per_px / 2 };
    expect(chooseMatrix([matrix, fine], 0.02)?.level).toBe(2);
    expect(chooseMatrix([matrix, fine], 0.01)?.level).toBe(3);
    expect(chooseMatrix([matrix, fine], 0.001)?.level).toBe(3);
  });
});

test("statePill flags offline and auth errors", () => {
  expect(statePill("auth_error")).toBe("danger");
  expect(statePill("recent")).toBe("ok");
  expect(statePill(undefined)).toBe("muted");
});
