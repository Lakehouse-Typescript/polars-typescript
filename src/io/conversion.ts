import {
  type DataType,
  type Row,
  type Value,
  type Schema,
  Struct,
  List,
  ComputeError,
} from "../core/types.js";
import { cast } from "../core/values.js";
export interface Decoder {
  dtype: DataType;
  read: (v: unknown) => Value;
}
export function decodeAs(dtype: DataType): Decoder {
  return { dtype, read: (x) => cast(x, dtype) };
}
export function decodeDate(
  unit: "d" | "s" | "ms" | "us" | "ns",
  dtype: DataType = "Datetime",
): Decoder {
  const divisor = { d: 1n, s: 1n, ms: 1n, us: 1000n, ns: 1000000n }[unit];
  const scale = unit === "d" ? 86400000 : unit === "s" ? 1000 : 1;
  return {
    dtype,
    read: (x) => {
      if (x == null) return null;
      const n = BigInt(x as bigint);
      const millis = Number(n / divisor - (n % divisor < 0n ? 1n : 0n)) * scale;
      if (!Number.isFinite(new Date(millis).getTime()))
        throw new ComputeError("Date outside JavaScript range");
      return new Date(millis);
    },
  };
}
export function decodeList(inner: Decoder): Decoder {
  return {
    dtype: List(inner.dtype),
    read: (v) =>
      v == null ? null : Array.from(v as unknown[], (x) => inner.read(x)),
  };
}
export function decodeStruct(fields: Map<string, Decoder>): Decoder {
  return {
    dtype: Struct(decoderSchema(fields)),
    read: (v) =>
      v == null
        ? null
        : Object.fromEntries(
            Array.from(fields, ([k, d]) => [k, d.read((v as Row)[k])]),
          ),
  };
}
export function decoderSchema(fields: Map<string, Decoder>): Schema {
  return Object.fromEntries(Array.from(fields, ([k, d]) => [k, d.dtype]));
}
export function encodeValue(
  value: Value,
  t: DataType,
  format: "arrow" | "parquet",
): unknown {
  if (value === null) return null;
  if (t === "Date") return +(value as Date) / 86400000;
  if (t === "Datetime")
    return BigInt(+(value as Date)) * (format === "arrow" ? 1n : 1000n);
  if (format === "parquet" && t === "UInt32") return BigInt(value as number);
  if (typeof t === "object") {
    if (t.kind === "List")
      return (value as Value[]).map((x) => encodeValue(x, t.inner, format));
    return Object.fromEntries(
      Object.entries(t.fields).map(([k, dtype]) => [
        k,
        encodeValue((value as Row)[k], dtype, format),
      ]),
    );
  }
  return value;
}
