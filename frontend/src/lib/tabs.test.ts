import { expect, test } from "bun:test";
import { nextTabIndex } from "./tabs";

test("arrow keys wrap, Home/End jump, other keys are ignored", () => {
  expect(nextTabIndex("ArrowRight", 3, 4)).toBe(0);
  expect(nextTabIndex("ArrowLeft", 0, 4)).toBe(3);
  expect(nextTabIndex("Home", 2, 4)).toBe(0);
  expect(nextTabIndex("End", 0, 4)).toBe(3);
  expect(nextTabIndex("Enter", 1, 4)).toBeNull();
  expect(nextTabIndex("ArrowRight", 0, 0)).toBeNull();
});
