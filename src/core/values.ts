import {
  type Column,
  type ColumnInput,
  type DataType,
  type Value,
  ComputeError,
  SchemaError,
  cloneType,
  inferMany,
  typeName,
} from "./types.js";

export function copy(value: Value): Value {
  if (value === null || typeof value !== "object") return value;
  if (value instanceof Date) return new Date(value);
  if (value instanceof Uint8Array) return new Uint8Array(value);
  if (Array.isArray(value)) return value.map(copy);
  return Object.fromEntries(
    Object.entries(value).map(([k, v]) => [k, copy(v)]),
  );
}
export function parseDate(value: string): Date {
  const match =
    /^(\d{4})-(\d{2})-(\d{2})(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/.exec(
      value,
    );
  if (!match) throw new ComputeError("Expected an ISO 8601 date or datetime");
  const date = new Date(value.slice(0, 10) + "T00:00:00Z");
  if (
    !Number.isFinite(+date) ||
    date.toISOString().slice(0, 10) !== value.slice(0, 10)
  )
    throw new ComputeError("Invalid calendar date");
  if (value.length === 10) return date;
  const full = new Date(
    value.replace(" ", "T") +
      (/(?:Z|[+-]\d{2}:?\d{2})$/.test(value) ? "" : "Z"),
  );
  if (!Number.isFinite(+full)) throw new ComputeError("Invalid datetime");
  return full;
}
function numeric(value: unknown): number {
  if (
    typeof value === "number" ||
    typeof value === "boolean" ||
    typeof value === "bigint"
  )
    return Number(value);
  if (
    typeof value === "string" &&
    /^[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)$/i.test(
      value,
    )
  ) {
    if (/inf/i.test(value)) return value.startsWith("-") ? -Infinity : Infinity;
    return Number(value);
  }
  throw new ComputeError("Expected a numeric value");
}
function integer(value: unknown, unsigned: boolean): bigint {
  let n: bigint;
  if (typeof value === "number" && Number.isSafeInteger(Math.trunc(value)))
    n = BigInt(Math.trunc(value));
  else if (
    (typeof value === "string" && /^[+-]?\d+$/.test(value)) ||
    typeof value === "bigint" ||
    typeof value === "boolean"
  )
    n = BigInt(value);
  else throw new ComputeError("Expected an exact integer");
  if (n !== (unsigned ? BigInt.asUintN(64, n) : BigInt.asIntN(64, n)))
    throw new ComputeError("Integer out of range");
  return n;
}
function convert(value: unknown, t: DataType): Value {
  if (value == null) return null;
  if (t === "Null") throw new ComputeError("Expected null");
  if (typeof t === "object") {
    if (t.kind === "List" && Array.isArray(value))
      return Array.from(value, (v) => convert(v, t.inner));
    if (
      t.kind === "Struct" &&
      typeof value === "object" &&
      !Array.isArray(value) &&
      !(value instanceof Uint8Array) &&
      !(value instanceof Date)
    ) {
      return Object.fromEntries(
        Object.entries(t.fields).map(([k, dtype]) => [
          k,
          convert(
            Object.hasOwn(value, k)
              ? (value as Record<string, unknown>)[k]
              : null,
            dtype,
          ),
        ]),
      );
    }
  } else
    switch (t) {
      case "String":
        if (value instanceof Date) return value.toISOString();
        if (typeof value !== "object") return String(value);
        break;
      case "Boolean":
        if (typeof value === "boolean") return value;
        if (typeof value === "number" || typeof value === "bigint")
          return value !== 0 && value !== 0n;
        if (typeof value === "string" && /^(true|false)$/i.test(value))
          return value.toLowerCase() === "true";
        break;
      case "Float64":
        return numeric(value);
      case "UInt32":
      case "Int32": {
        if (typeof value === "string" && !/^[+-]?\d+$/.test(value)) break;
        const n = Math.trunc(numeric(value));
        if (t === "Int32" ? n === (n | 0) : n === n >>> 0) return n;
        break;
      }
      case "Int64":
      case "UInt64":
        return integer(value, t === "UInt64");
      case "Date":
      case "Datetime": {
        const date =
          typeof value === "string"
            ? parseDate(value)
            : new Date(
                value instanceof Date
                  ? +value
                  : numeric(value) * (t === "Date" ? 86400000 : 1),
              );
        if (!Number.isFinite(+date)) break;
        if (t === "Date") date.setUTCHours(0, 0, 0, 0);
        return date;
      }
      case "Binary":
        if (value instanceof Uint8Array) return new Uint8Array(value);
        if (typeof value === "string") return new TextEncoder().encode(value);
        break;
    }
  throw new ComputeError(`Cannot cast value to ${typeName(t)}`);
}
export function cast(value: unknown, t: DataType, strict = true): Value {
  try {
    return convert(value, t);
  } catch (error) {
    if (!strict) return null;
    throw new ComputeError(
      `Failed to cast ${String(value)} to ${typeName(t)}`,
      { cause: error },
    );
  }
}
export function makeColumn(
  input: ColumnInput,
  dtype?: DataType,
  strict = true,
): Column {
  if (
    typeof input === "string" ||
    input == null ||
    !(
      Symbol.iterator in Object(input) ||
      Number.isSafeInteger((input as ArrayLike<Value>).length)
    )
  )
    throw new SchemaError("Expected a column of values");
  const values = Array.from(input);
  if (dtype === undefined) {
    if (input instanceof Int32Array) dtype = "Int32";
    if (input instanceof Uint32Array) dtype = "UInt32";
    if (input instanceof BigInt64Array) dtype = "Int64";
    if (input instanceof BigUint64Array) dtype = "UInt64";
    if (input instanceof Float32Array || input instanceof Float64Array)
      dtype = "Float64";
  }
  const t = dtype === undefined ? inferMany(values) : cloneType(dtype);
  for (let i = 0; i < values.length; i++)
    values[i] = cast(values[i], t, strict);
  return { dtype: t, values: values as Value[] };
}
export function key(value: Value): string {
  if (value === null) return "z";
  switch (typeof value) {
    case "number":
      return "n" + value;
    case "bigint":
      return "i" + value;
    case "string":
      return "s" + JSON.stringify(value);
    case "boolean":
      return value ? "t" : "f";
  }
  if (value instanceof Date) return "d" + value.getTime();
  if (value instanceof Uint8Array) return "b[" + value.join(",") + "]";
  if (Array.isArray(value)) return "[" + value.map(key).join(",") + "]";
  return (
    "{" +
    Object.keys(value)
      .sort()
      .map(
        (k) =>
          JSON.stringify(k) + ":" + key((value as Record<string, Value>)[k]),
      )
      .join(",") +
    "}"
  );
}
export function compare(a: Value, b: Value): number {
  if (a === b) return 0;
  if (a === null) return -1;
  if (b === null) return 1;
  if (typeof a === "number" && Number.isNaN(a)) return Number.isNaN(b) ? 0 : 1;
  if (typeof b === "number" && Number.isNaN(b)) return -1;
  if (a instanceof Date && b instanceof Date) return +a - +b;
  if (typeof a === "string" && typeof b === "string") {
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      const delta = a.codePointAt(i)! - b.codePointAt(i)!;
      if (delta) return delta;
    }
    return a.length - b.length;
  }
  if (
    (Array.isArray(a) || a instanceof Uint8Array) &&
    (Array.isArray(b) || b instanceof Uint8Array)
  ) {
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      const delta = compare(a[i], b[i]);
      if (delta) return delta;
    }
    return a.length - b.length;
  }
  if (typeof a === "object" || typeof b === "object")
    return compare(key(a), key(b));
  if (
    typeof a !== typeof b &&
    !(
      (typeof a === "number" || typeof a === "bigint") &&
      (typeof b === "number" || typeof b === "bigint")
    )
  )
    return compare(key(a), key(b));
  return a < b ? -1 : a > b ? 1 : 0;
}
export function order(a: Value, b: Value, desc = false, nullsLast = false) {
  if (a === null || b === null) return (nullsLast ? -1 : 1) * compare(a, b);
  return (desc ? -1 : 1) * compare(a, b);
}
