export type Value =
  | null
  | boolean
  | number
  | bigint
  | string
  | Date
  | Uint8Array
  | readonly Value[]
  | { readonly [key: string]: Value };
export type Row = Record<string, Value>;
export type Schema = Readonly<Record<string, DataType>>;
export type DataType =
  | "Null"
  | "Boolean"
  | "Int32"
  | "UInt32"
  | "Int64"
  | "UInt64"
  | "Float64"
  | "String"
  | "Date"
  | "Datetime"
  | "Binary"
  | { readonly kind: "List"; readonly inner: DataType }
  | { readonly kind: "Struct"; readonly fields: Schema };
export function List(inner: DataType): DataType {
  return Object.freeze({ kind: "List", inner });
}
export function Struct(fields: Schema): DataType {
  return Object.freeze({
    kind: "Struct",
    fields: Object.freeze({ ...fields }),
  });
}
export const types = {
  Null: "Null",
  Boolean: "Boolean",
  Int32: "Int32",
  UInt32: "UInt32",
  Int64: "Int64",
  UInt64: "UInt64",
  Float64: "Float64",
  String: "String",
  Date: "Date",
  Datetime: "Datetime",
  Binary: "Binary",
  List,
  Struct,
} as const;
export type ColumnInput =
  Iterable<Value | undefined> | ArrayLike<Value | undefined>;
export type Columns = Readonly<Record<string, ColumnInput>>;
export interface Column {
  readonly values: readonly Value[];
  readonly dtype: DataType;
}
export interface Table {
  readonly height: number;
  readonly columns: ReadonlyMap<string, Column>;
}
export type Names = string | readonly string[];
export type Closed = "both" | "left" | "right" | "none";
export class PolarsError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = new.target.name;
  }
}
export class ColumnNotFoundError extends PolarsError {}
export class DuplicateError extends PolarsError {}
export class SchemaError extends PolarsError {}
export class ShapeError extends PolarsError {}
export class ComputeError extends PolarsError {}
export class InvalidOperationError extends PolarsError {}
export function checkInt(n: number, name: string, min = 0): number {
  if (!Number.isSafeInteger(n) || n < min)
    throw new RangeError(`${name} must be an integer >= ${min}`);
  return n;
}
export function names(input: Names): string[] {
  return typeof input === "string" ? [input] : [...input];
}
export function uniqueNames(input: readonly string[]): void {
  const seen = new Set<string>();
  for (const name of input) {
    if (typeof name !== "string")
      throw new SchemaError("Expected a string column name");
    if (seen.has(name)) throw new DuplicateError(`Duplicate column "${name}"`);
    seen.add(name);
  }
}
export function isBig(t: DataType) {
  return t === "Int64" || t === "UInt64";
}
export function isNumeric(t: DataType) {
  return t === "Int32" || t === "UInt32" || t === "Float64" || isBig(t);
}
export function isTemporal(t: DataType) {
  return t === "Date" || t === "Datetime";
}
export function typeName(t: DataType): string {
  if (typeof t === "string") return t;
  if (t.kind === "List") return `List(${typeName(t.inner)})`;
  return `Struct(${Object.entries(t.fields)
    .map(([k, v]) => JSON.stringify(k) + ":" + typeName(v))
    .join(",")})`;
}
export function sameType(a: DataType, b: DataType) {
  return a === b || typeName(a) === typeName(b);
}
export function common(a: DataType, b: DataType): DataType {
  if (a === "Null" || sameType(a, b)) return b;
  if (b === "Null") return a;
  if (isNumeric(a) && isNumeric(b)) {
    if (isBig(a) || isBig(b)) {
      if ((isBig(a) && isBig(b)) || a === "Float64" || b === "Float64")
        throw new SchemaError(
          `Choose an explicit cast for ${typeName(a)} and ${typeName(b)}`,
        );
      return isBig(a) ? a : b;
    }
    return "Float64";
  }
  if (isTemporal(a) && isTemporal(b)) return "Datetime";
  if (typeof a === "object" && typeof b === "object") {
    if (a.kind === "List" && b.kind === "List")
      return List(common(a.inner, b.inner));
    if (a.kind === "Struct" && b.kind === "Struct") {
      const map = new Map(Object.entries(a.fields));
      for (const [k, t] of Object.entries(b.fields))
        map.set(k, common(map.get(k) ?? "Null", t));
      return Struct(Object.fromEntries(map));
    }
  }
  throw new SchemaError(`Incompatible types ${typeName(a)} and ${typeName(b)}`);
}
export function infer(value: unknown): DataType {
  if (value == null) return "Null";
  if (typeof value === "boolean") return "Boolean";
  if (typeof value === "number")
    return Number.isInteger(value) &&
      value >= -2147483648 &&
      value <= 2147483647
      ? "Int32"
      : "Float64";
  if (typeof value === "bigint")
    return value > 9223372036854775807n ? "UInt64" : "Int64";
  if (typeof value === "string") return "String";
  if (value instanceof Date) return "Datetime";
  if (value instanceof Uint8Array) return "Binary";
  if (Array.isArray(value)) return List(inferMany(value));
  if (
    typeof value === "object" &&
    (Object.getPrototypeOf(value) === Object.prototype ||
      Object.getPrototypeOf(value) === null)
  ) {
    return Struct(
      Object.fromEntries(Object.entries(value).map(([k, v]) => [k, infer(v)])),
    );
  }
  throw new SchemaError(`Unsupported value of type ${typeof value}`);
}
export function inferMany(values: readonly unknown[]): DataType {
  let t: DataType = "Null";
  for (const v of values) {
    const next = infer(v);
    if (isBig(t) && isBig(next) && t !== next) t = "UInt64";
    else t = common(t, next);
  }
  return t;
}
export function cloneType(t: DataType): DataType {
  if (typeof t === "string") {
    if (!Object.hasOwn(types, t) || typeof types[t] !== "string")
      throw new SchemaError(`Unknown data type ${t}`);
    return t;
  }
  if (t.kind === "List") return List(cloneType(t.inner));
  if (t.kind === "Struct")
    return Struct(
      Object.fromEntries(
        Object.entries(t.fields).map(([k, v]) => [k, cloneType(v)]),
      ),
    );
  throw new SchemaError("Invalid data type");
}
