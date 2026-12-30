import {
  streamParquet,
  writeParquet as encode,
  writeParquetStream as encodeStream,
  type ParquetType,
  type ParquetFileLayout,
  type ParquetWriteOptions,
  type ParquetReadOptions as ReadOptions,
  type RangeFile,
  type ParquetSchema,
  type ParquetFilter,
} from "parquet-typescript";
import {
  type DataType,
  type Value,
  type Schema,
  type Table,
  SchemaError,
  InvalidOperationError,
  uniqueNames,
  sameType,
  checkInt,
} from "../core/types.js";
import { openLayout } from "./parquet-ranges.js";
import { table } from "../core/table.js";
import { type DataFrame, dataOf } from "../frame/frame.js";
import { type LazyFrame, lazy } from "../lazy/lazy.js";
import { type CollectOptions, type Source } from "../lazy/plan.js";
import {
  type Decoder,
  decodeAs,
  decodeDate,
  decodeStruct,
  decodeList,
  decoderSchema,
  encodeValue,
} from "./conversion.js";
type Tree = ParquetFileLayout["tree"];
export type ParquetInput = Uint8Array | ArrayBuffer | RangeFile;
/** Each action starts a new listing. The caller owns the yielded range readers. */
export type ParquetSourceFactory = (options: {
  signal?: AbortSignal;
}) => AsyncIterable<ParquetInput>;
export type ParquetSource =
  ParquetInput | readonly ParquetInput[] | ParquetSourceFactory;
export type { ParquetWriteOptions, RangeFile };
export interface ParquetReadOptions extends ReadOptions {
  columns?: readonly string[];
}
let supportsNull = false;
function parquetNull(): ParquetType {
  // Older writers omit unknown fields next to concrete ones. A file with
  // just this field must be writable before we can rely on its presence.
  if (!supportsNull) {
    try {
      encode([{ name: "value", type: "unknown" }], []);
    } catch (cause) {
      throw new InvalidOperationError(
        "Choose an explicit type for all-null columns or use a Parquet writer with logical NULL support",
        { cause },
      );
    }
    supportsNull = true;
  }
  return "unknown";
}
function parquetType(t: DataType): ParquetType {
  if (typeof t === "object") {
    if (t.kind === "List")
      return { type: "list", element: parquetType(t.inner) };
    return { type: "struct", fields: parquetFields(t.fields) };
  }
  if (t === "Null") return parquetNull();
  if (t === "UInt64")
    throw new InvalidOperationError(
      "Choose Int64 or String for UInt64 Parquet output",
    );
  return (
    {
      String: "string",
      Boolean: "boolean",
      Int32: "int",
      UInt32: "long",
      Int64: "long",
      Float64: "double",
      Date: "date",
      Datetime: "timestamptz",
      Binary: "binary",
    } as const
  )[t];
}
function parquetFields(schema: Schema): ParquetSchema {
  return Object.entries(schema).map(([name, t]) => ({
    name,
    type: parquetType(t),
  }));
}
function* encodedRows(df: DataFrame) {
  const { columns, height } = dataOf(df);
  for (let i = 0; i < height; i++)
    yield Object.fromEntries(
      Array.from(columns, ([k, c]) => [
        k,
        encodeValue(c.values[i], c.dtype, "parquet"),
      ]),
    );
}
export function writeParquet(df: DataFrame, options?: ParquetWriteOptions) {
  return encode(parquetFields(df.schema), [...encodedRows(df)], options);
}
export async function* writeParquetStream(
  input: DataFrame | LazyFrame,
  options: ParquetWriteOptions & CollectOptions = {},
) {
  const stream =
    "collectBatches" in input
      ? input.collectBatches(options)
      : input.lazy().collectBatches(options);
  try {
    const first = await stream.next();
    if (first.done) return;
    const schema = parquetFields(first.value.schema);
    async function* rows() {
      if (!first.done) yield* encodedRows(first.value);
      for await (const batch of stream) yield* encodedRows(batch);
    }
    yield* encodeStream(schema, rows(), {
      ...options,
      batchRows: options.batchSize,
    });
  } finally {
    await stream.return(undefined);
  }
}
function decoder(tree: Tree): Decoder {
  const { element: e, children } = tree;
  const logical = e.logical_type;
  const annotation = logical?.type ?? e.converted_type;
  switch (annotation) {
    case "LIST":
      return decodeList(decoder(children[0].children[0] ?? children[0]));
    case "MAP":
      throw new InvalidOperationError(
        "Expected a list or struct for nested Parquet data",
      );
    case "NULL":
      return decodeAs("Null");
    case "DATE":
      return decodeDate("d", "Date");
    case "TIMESTAMP":
    case "TIMESTAMP_MICROS":
    case "TIMESTAMP_MILLIS":
      return decodeDate(
        logical?.type === "TIMESTAMP" && logical.unit === "NANOS" ? "ns" : "us",
      );
    case "STRING":
    case "UTF8":
    case "JSON":
    case "DECIMAL":
    case "ENUM":
    case "UUID":
      return decodeAs("String");
    case "UINT_64":
      return decodeAs("UInt64");
    case "UINT_32":
      return decodeAs("UInt32");
    case "INTEGER":
      if (logical?.type === "INTEGER" && !logical.isSigned)
        return decodeAs(logical.bitWidth === 64 ? "UInt64" : "UInt32");
      break;
    case "TIME":
    case "TIME_MICROS":
    case "TIME_MILLIS":
      throw new InvalidOperationError(
        "Time-of-day columns need an explicit conversion",
      );
  }
  if (children.length)
    return decodeStruct(
      new Map(children.map((c) => [c.element.name, decoder(c)])),
    );
  switch (e.type) {
    case "INT96":
      return decodeDate("us");
    case "INT64":
      return decodeAs("Int64");
    case "INT32":
      return decodeAs("Int32");
    case "BOOLEAN":
      return decodeAs("Boolean");
    case "FLOAT":
    case "DOUBLE":
      return decodeAs("Float64");
    case "BYTE_ARRAY":
    case "FIXED_LEN_BYTE_ARRAY":
      return decodeAs("Binary");
    default:
      throw new InvalidOperationError(`Unsupported Parquet field ${e.name}`);
  }
}
function both(a?: ParquetFilter, b?: ParquetFilter): ParquetFilter | undefined {
  return a && b ? { op: "and", predicates: [a, b] } : (a ?? b);
}
async function* fixedFiles(input: ParquetInput | readonly ParquetInput[]) {
  if ("read" in input || "byteLength" in input) yield input;
  else yield* input;
}
async function openPart(
  input: ParquetInput,
  opts: ParquetReadOptions,
  signal?: AbortSignal,
) {
  const { tree, file } = await openLayout(input, signal, opts.readLimits);
  const nodes = new Map(tree.children.map((node) => [node.element.name, node]));
  const names = opts.columns ?? [...nodes.keys()];
  uniqueNames(names);
  const fields = new Map(
    names.map((name) => {
      const node = nodes.get(name);
      if (!node) throw new SchemaError(`Parquet column "${name}" not found`);
      return [name, decoder(node)];
    }),
  );
  return { file, fields };
}
function checkPart(
  schema: Schema,
  fields: Map<string, Decoder>,
  index: number,
) {
  if (fields.size !== Object.keys(schema).length)
    throw new SchemaError(
      `Parquet file ${index} has a different number of columns`,
    );
  for (const [name, field] of fields) {
    if (!Object.hasOwn(schema, name) || !sameType(schema[name], field.dtype))
      throw new SchemaError(
        `Parquet file ${index} differs at column "${name}"`,
      );
  }
}
function readLimit(limit: number | bigint | undefined, requested?: number) {
  if (limit !== undefined && typeof limit !== "bigint")
    checkInt(limit, "limit");
  if (typeof limit === "bigint" && (limit < 0n || limit >= 1n << 63n))
    throw new RangeError("limit must fit a nonnegative signed 64-bit integer");
  if (
    requested !== undefined &&
    Number.isSafeInteger(requested) &&
    (limit === undefined || requested < limit)
  )
    return BigInt(requested);
  return limit === undefined ? undefined : BigInt(limit);
}
async function* readPart(
  part: Awaited<ReturnType<typeof openPart>>,
  options: ParquetReadOptions & { columns: readonly string[] },
  size = 8192,
) {
  const cols = options.columns.map((name) => ({
    name,
    d: part.fields.get(name)!,
    values: [] as Value[],
  }));
  const flush = (height: number): Table =>
    table(
      cols.map((c) => {
        const values = c.values;
        c.values = [];
        return [c.name, { dtype: c.d.dtype, values }] as const;
      }),
      height,
    );
  let n = 0;
  for await (const row of streamParquet(part.file, options)) {
    for (const c of cols) c.values.push(c.d.read(row[c.name]));
    if (++n === size) {
      yield flush(n);
      n = 0;
    }
  }
  if (n) yield flush(n);
}
export function parquetSource(
  input: ParquetSource,
  opts: ParquetReadOptions = {},
): Source {
  const label = "PARQUET SCAN";
  const pushFilter = opts.limit === undefined;
  return {
    label,
    pushFilter,
    async open(options) {
      const signal =
        opts.signal && options.signal && opts.signal !== options.signal
          ? AbortSignal.any([opts.signal, options.signal])
          : (opts.signal ?? options.signal);
      signal?.throwIfAborted();
      const files =
        typeof input === "function" ? input({ signal }) : fixedFiles(input);
      const listing = files[Symbol.asyncIterator]();
      const close = async () => {
        await listing.return?.();
      };
      async function next() {
        signal?.throwIfAborted();
        const item = await listing.next();
        signal?.throwIfAborted();
        return item.done ? undefined : openPart(item.value, opts, signal);
      }
      try {
        let part = await next();
        if (!part)
          throw new SchemaError(
            "Expected at least one Parquet file to infer a schema",
          );
        const schema = decoderSchema(part.fields);
        const names = [...part.fields.keys()];
        const source: Source = {
          label,
          schema,
          pushFilter,
          async *read(req) {
            const columns = req.columns ?? names;
            const filter = both(opts.filter, req.predicate);
            let remaining = readLimit(opts.limit, req.limit);
            let index = 1;
            while (part && remaining !== 0n) {
              if (index > 1) checkPart(schema, part.fields, index);
              const options = {
                ...opts,
                signal,
                columns,
                filter,
                limit: remaining,
              };
              for await (const batch of readPart(
                part,
                options,
                req.batchSize,
              )) {
                signal?.throwIfAborted();
                yield batch;
                signal?.throwIfAborted();
                if (remaining !== undefined) {
                  remaining -= BigInt(batch.height);
                  if (remaining === 0n) return;
                }
              }
              part = await next();
              index++;
            }
          },
        };
        return { source, close };
      } catch (error) {
        await close();
        throw error;
      }
    },
  };
}
export function scanParquet(
  input: ParquetSource,
  options?: ParquetReadOptions,
) {
  return lazy(parquetSource(input, options));
}
export async function readParquet(
  input: ParquetSource,
  options?: ParquetReadOptions,
) {
  return scanParquet(input, options).collect({ signal: options?.signal });
}
