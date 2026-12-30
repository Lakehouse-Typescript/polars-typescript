import {
  type DataType,
  type Value,
  common,
  InvalidOperationError,
  isBig,
  isNumeric,
} from "../core/types.js";
import { compare, cast } from "../core/values.js";
import { type Kernel, elementwise, expectType } from "./kernel.js";
import { normalizeBig, normalizeInt } from "./stats.js";
export type Arithmetic =
  "add" | "sub" | "mul" | "div" | "floorDiv" | "mod" | "pow";
export type Comparison =
  "eq" | "neq" | "lt" | "lte" | "gt" | "gte" | "eqMissing" | "neMissing";
export type Binary =
  Arithmetic | Comparison | "and" | "or" | "xor" | "fillNull" | "fillNan";
function math(op: Arithmetic, t: DataType, x: Value, y: Value): Value {
  if (x === null || y === null) return null;
  if (t === "String") return String(x) + String(y);
  if (isBig(t)) {
    const a = BigInt(x as number | bigint),
      b = BigInt(y as number | bigint);
    if (op === "add") return normalizeBig(a + b, t);
    if (op === "sub") return normalizeBig(a - b, t);
    if (op === "mul") return normalizeBig(a * b, t);
    if (op === "pow") {
      if (b < 0n)
        throw new InvalidOperationError(
          "Integer exponent must be non-negative",
        );
      let p = b,
        base = a,
        product = 1n;
      while (p) {
        if (p & 1n) product = normalizeBig(product * base, t);
        p >>= 1n;
        base = normalizeBig(base * base, t);
      }
      return product;
    }
    if (b === 0n) return null;
    const q = a / b - (a % b !== 0n && a < 0n !== b < 0n ? 1n : 0n);
    return normalizeBig(op === "mod" ? a - b * q : q, t);
  }
  const a = Number(x),
    b = Number(y);
  switch (op) {
    case "add":
      return normalizeInt(a + b, t);
    case "sub":
      return normalizeInt(a - b, t);
    case "mul":
      return t === "Float64" ? a * b : normalizeInt(Math.imul(a, b), t);
    case "div":
      return a / b;
    case "floorDiv":
      return !b && t !== "Float64" ? null : normalizeInt(Math.floor(a / b), t);
    case "mod":
      return !b && t !== "Float64"
        ? null
        : normalizeInt(a - b * Math.floor(a / b), t);
    case "pow": {
      if (t === "Float64") return a ** b;
      if (b < 0)
        throw new InvalidOperationError(
          "Integer exponent must be non-negative",
        );
      let n = b,
        base = a,
        result = 1;
      while (n) {
        if (n % 2) result = Math.imul(result, base);
        n = Math.floor(n / 2);
        base = Math.imul(base, base);
      }
      return normalizeInt(result, t);
    }
  }
}
function comparison(op: Comparison, x: Value, y: Value): Value {
  if (x === null || y === null) {
    if (op === "eqMissing") return x === y;
    if (op === "neMissing") return x !== y;
    return null;
  }
  const c = compare(x, y);
  switch (op) {
    case "eq":
    case "eqMissing":
      return c === 0;
    case "neq":
    case "neMissing":
      return c !== 0;
    case "lt":
      return c < 0;
    case "lte":
      return c <= 0;
    case "gt":
      return c > 0;
    case "gte":
      return c >= 0;
  }
}
function boolean(op: "and" | "or" | "xor", x: Value, y: Value): Value {
  if (op === "and" && (x === false || y === false)) return false;
  if (op === "or" && (x === true || y === true)) return true;
  if (x === null || y === null) return null;
  return op === "xor" ? x !== y : x;
}
export function binary(a: Kernel, b: Kernel, op: Binary): Kernel {
  const inputs = [a, b];
  if (op === "and" || op === "or" || op === "xor") {
    for (const k of inputs) expectType(k.dtype, ["Boolean"], op);
    return elementwise(inputs, "Boolean", (x, y) => boolean(op, x, y), {
      predicate:
        op !== "xor" && a.predicate && b.predicate
          ? { op, predicates: [a.predicate, b.predicate] }
          : undefined,
    });
  }
  const t = common(a.dtype, b.dtype);
  switch (op) {
    case "eq":
    case "neq":
    case "lt":
    case "lte":
    case "gt":
    case "gte":
    case "eqMissing":
    case "neMissing": {
      const v = b.literal;
      const safe =
        (typeof v === "number" && Number.isFinite(v)) ||
        typeof v === "bigint" ||
        typeof v === "boolean" ||
        typeof v === "string";
      const predicate =
        a.direct !== undefined &&
        safe &&
        op !== "eqMissing" &&
        op !== "neMissing" &&
        a.dtype === b.dtype &&
        a.dtype !== "Float64"
          ? { column: a.direct, op, value: v }
          : undefined;
      return elementwise(inputs, "Boolean", (x, y) => comparison(op, x, y), {
        predicate,
      });
    }
    case "fillNull":
    case "fillNan":
      return elementwise(inputs, t, (x, y) =>
        cast((op === "fillNull" ? x === null : Number.isNaN(x)) ? y : x, t),
      );
    default: {
      if (t !== "Null" && !isNumeric(t) && !(t === "String" && op === "add"))
        throw new InvalidOperationError(`Invalid input for ${op}`);
      const dtype = op === "div" ? "Float64" : t;
      return elementwise(inputs, dtype, (x, y) => math(op, dtype, x, y));
    }
  }
}
