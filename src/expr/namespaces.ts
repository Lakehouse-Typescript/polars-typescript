import {
  type DataType,
  type Value,
  type Row,
  InvalidOperationError,
  ColumnNotFoundError,
  List,
  checkInt,
} from "../core/types.js";
import { key, parseDate, compare, cast } from "../core/values.js";
import { type OutputType, expectType } from "./kernel.js";
import { aggregate, outputType } from "./stats.js";
export type Mapper<T> = (
  dtype: OutputType,
  fn: (value: Value, t: DataType) => Value,
) => T;
function regex(pattern: RegExp | string, global = false) {
  const flags =
    typeof pattern === "string" ? "u" : pattern.flags.replace(/[gy]/g, "");
  return new RegExp(pattern, flags + (global ? "g" : ""));
}
function slice<T>(v: readonly T[], offset: number, length?: number) {
  checkInt(offset, "offset", Number.MIN_SAFE_INTEGER);
  if (length !== undefined) checkInt(length, "length");
  const start = offset < 0 ? Math.max(0, v.length + offset) : offset;
  return v.slice(start, length === undefined ? undefined : start + length);
}
export class StringMethods<T> {
  constructor(private readonly map: Mapper<T>) {}
  private apply(type: DataType, fn: (x: string) => Value) {
    return this.map(
      (t) => {
        expectType(t, ["String"], "str");
        return type;
      },
      (x) => (x === null ? null : fn(x as string)),
    );
  }
  toUppercase() {
    return this.apply("String", (x) => x.toUpperCase());
  }
  toLowercase() {
    return this.apply("String", (x) => x.toLowerCase());
  }
  stripChars(chars?: string) {
    if (chars === undefined) return this.apply("String", (x) => x.trim());
    const set = new Set(chars);
    return this.apply("String", (x) => {
      const letters = Array.from(x);
      let a = 0,
        b = letters.length;
      while (a < b && set.has(letters[a])) a++;
      while (b > a && set.has(letters[b - 1])) b--;
      return letters.slice(a, b).join("");
    });
  }
  stripPrefix(prefix: string) {
    return this.apply("String", (x) =>
      x.startsWith(prefix) ? x.slice(prefix.length) : x,
    );
  }
  stripSuffix(suffix: string) {
    return this.apply("String", (x) =>
      suffix && x.endsWith(suffix) ? x.slice(0, -suffix.length) : x,
    );
  }
  lenChars() {
    return this.apply("UInt32", (x) => Array.from(x).length);
  }
  lenBytes() {
    const enc = new TextEncoder();
    return this.apply("UInt32", (x) => enc.encode(x).length);
  }
  contains(pattern: string | RegExp, options: { literal?: boolean } = {}) {
    if (options.literal)
      return this.apply("Boolean", (x) => x.includes(String(pattern)));
    const re = regex(pattern);
    return this.apply("Boolean", (x) => re.test(x));
  }
  startsWith(prefix: string) {
    return this.apply("Boolean", (x) => x.startsWith(prefix));
  }
  endsWith(suffix: string) {
    return this.apply("Boolean", (x) => x.endsWith(suffix));
  }
  slice(offset: number, length?: number) {
    return this.apply("String", (x) =>
      slice(Array.from(x), offset, length).join(""),
    );
  }
  split(by: string) {
    return this.apply(List("String"), (x) =>
      by === "" ? Array.from(x) : x.split(by),
    );
  }
  replace(
    pattern: string | RegExp,
    value: string,
    options: { literal?: boolean } = {},
  ) {
    const re = options.literal ? String(pattern) : regex(pattern);
    return this.apply("String", (x) => x.replace(re, value));
  }
  replaceAll(
    pattern: string | RegExp,
    value: string,
    options: { literal?: boolean } = {},
  ) {
    const re = options.literal ? String(pattern) : regex(pattern, true);
    return this.apply("String", (x) => x.replaceAll(re, value));
  }
  extract(pattern: string | RegExp, group = 1) {
    const re = regex(pattern);
    checkInt(group, "group");
    return this.apply("String", (x) => re.exec(x)?.[group] ?? null);
  }
  extractAll(pattern: string | RegExp) {
    const re = regex(pattern, true);
    return this.apply(List("String"), (x) => x.match(re) ?? []);
  }
  countMatches(pattern: string | RegExp) {
    const re = regex(pattern, true);
    return this.apply("UInt32", (x) => x.match(re)?.length ?? 0);
  }
  toDate(options: { strict?: boolean } = {}) {
    return this.apply("Date", (x) => cast(x, "Date", options.strict));
  }
  toDatetime(options: { strict?: boolean } = {}) {
    return this.apply("Datetime", (x) =>
      options.strict === false ? cast(x, "Datetime", false) : parseDate(x),
    );
  }
}
export class DateMethods<T> {
  constructor(private readonly map: Mapper<T>) {}
  private apply(type: DataType, fn: (x: Date) => Value) {
    return this.map(
      (t) => {
        expectType(t, ["Date", "Datetime"], "dt");
        return type;
      },
      (x) => (x === null ? null : fn(x as Date)),
    );
  }
  year() {
    return this.apply("Int32", (x) => x.getUTCFullYear());
  }
  quarter() {
    return this.apply("Int32", (x) => Math.floor(x.getUTCMonth() / 3) + 1);
  }
  month() {
    return this.apply("Int32", (x) => x.getUTCMonth() + 1);
  }
  day() {
    return this.apply("Int32", (x) => x.getUTCDate());
  }
  weekday() {
    return this.apply("Int32", (x) => x.getUTCDay() || 7);
  }
  ordinalDay() {
    return this.apply("Int32", (x) => {
      const start = new Date(x);
      start.setUTCMonth(0, 1);
      return Math.round((+x - +start) / 86400000) + 1;
    });
  }
  hour() {
    return this.apply("Int32", (x) => x.getUTCHours());
  }
  minute() {
    return this.apply("Int32", (x) => x.getUTCMinutes());
  }
  second() {
    return this.apply("Int32", (x) => x.getUTCSeconds());
  }
  millisecond() {
    return this.apply("Int32", (x) => x.getUTCMilliseconds());
  }
  date() {
    return this.apply("Date", (x) => cast(x, "Date"));
  }
  timestamp(unit: "ms" | "us" | "ns" = "ms") {
    return this.apply(
      "Int64",
      (x) => BigInt(+x) * { ms: 1n, us: 1000n, ns: 1000000n }[unit],
    );
  }
  truncate(every: string) {
    const span = duration(every);
    if (span < 1) throw new RangeError("Expected a positive interval");
    const origin = every.endsWith("w") ? -3 * 86400000 : 0;
    return this.apply(
      "Datetime",
      (x) => new Date(origin + Math.floor((+x - origin) / span) * span),
    );
  }
  strftime(format: string) {
    return this.apply("String", (x) => {
      const s = x.toISOString();
      const parts: Record<string, string> = {
        "%": "%",
        Y: s.slice(0, 4),
        m: s.slice(5, 7),
        d: s.slice(8, 10),
        H: s.slice(11, 13),
        M: s.slice(14, 16),
        S: s.slice(17, 19),
        F: s.slice(0, 10),
        T: s.slice(11, 19),
        f: s.slice(20, 23) + "000000",
        u: String(x.getUTCDay() || 7),
      };
      return format.replace(/%(.)/g, (_, c: string) => {
        if (!Object.hasOwn(parts, c))
          throw new InvalidOperationError(`Unknown format %${c}`);
        return parts[c];
      });
    });
  }
}
export function duration(every: string): number {
  const match = /^(-?\d+)(ms|s|m|h|d|w)$/.exec(every);
  if (!match) throw new InvalidOperationError(`Invalid duration "${every}"`);
  const units: Record<string, number> = {
    ms: 1,
    s: 1000,
    m: 60000,
    h: 3600000,
    d: 86400000,
    w: 604800000,
  };
  return checkInt(
    Number(match[1]) * units[match[2]],
    "duration",
    Number.MIN_SAFE_INTEGER,
  );
}
function inner(t: DataType): DataType {
  if (t === "Null") return t;
  if (typeof t !== "object" || t.kind !== "List")
    throw new InvalidOperationError("Expected a list");
  return t.inner;
}
export class ListMethods<T> {
  constructor(private readonly map: Mapper<T>) {}
  private apply(
    type: OutputType,
    fn: (v: readonly Value[], t: DataType) => Value,
  ) {
    return this.map(
      (t) => {
        const dtype = inner(t);
        return typeof type === "function" ? type(dtype) : type;
      },
      (x, t) => (x === null ? null : fn(x as Value[], inner(t))),
    );
  }
  len() {
    return this.apply("UInt32", (v) => v.length);
  }
  get(index: number, options: { nullOnOob?: boolean } = {}) {
    checkInt(index, "index", Number.MIN_SAFE_INTEGER);
    return this.apply(
      (t) => t,
      (v) => {
        const value = v.at(index);
        if (value === undefined && !options.nullOnOob)
          throw new RangeError("List index out of bounds");
        return value ?? null;
      },
    );
  }
  first() {
    return this.get(0, { nullOnOob: true });
  }
  last() {
    return this.get(-1, { nullOnOob: true });
  }
  slice(offset: number, length?: number) {
    return this.apply(List, (v) => slice(v, offset, length));
  }
  reverse() {
    return this.apply(List, (v) => v.slice().reverse());
  }
  sort(options: { descending?: boolean } = {}) {
    return this.apply(List, (v) =>
      v.slice().sort((a, b) => compare(a, b) * (options.descending ? -1 : 1)),
    );
  }
  unique() {
    return this.apply(List, (v) => [
      ...new Map(v.map((x) => [key(x), x])).values(),
    ]);
  }
  contains(value: Value) {
    const target = key(value);
    return this.apply("Boolean", (v) => v.some((x) => key(x) === target));
  }
  join(by: string, options: { ignoreNulls?: boolean } = {}) {
    return this.apply(
      (t) => {
        expectType(t, ["String"], "join");
        return "String";
      },
      (v) =>
        options.ignoreNulls === false && v.includes(null)
          ? null
          : v.filter((x) => x !== null).join(by),
    );
  }
  private reduce(op: "sum" | "mean" | "min" | "max" | "nUnique") {
    return this.apply(
      (t) => outputType(op, t),
      (v, t) => aggregate(v, t, op),
    );
  }
  sum() {
    return this.reduce("sum");
  }
  mean() {
    return this.reduce("mean");
  }
  min() {
    return this.reduce("min");
  }
  max() {
    return this.reduce("max");
  }
  nUnique() {
    return this.reduce("nUnique");
  }
}
export class StructMethods<T> {
  constructor(private readonly map: Mapper<T>) {}
  field(name: string) {
    return this.map(
      (t) => {
        if (typeof t !== "object" || t.kind !== "Struct")
          throw new InvalidOperationError("Expected a struct");
        if (!Object.hasOwn(t.fields, name))
          throw new ColumnNotFoundError(`Field "${name}" not found`);
        return t.fields[name];
      },
      (x) => (x === null ? null : (x as Row)[name]),
    );
  }
}
