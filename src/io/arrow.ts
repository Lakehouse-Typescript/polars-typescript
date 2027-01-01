import * as arrow from "arrow-typescript";
import {
  type DataType,
  type Column,
  uniqueNames,
  InvalidOperationError,
} from "../core/types.js";
import { table } from "../core/table.js";
import { type DataFrame, frame, dataOf } from "../frame/frame.js";
import type { LazyFrame } from "../lazy/lazy.js";
import type { CollectOptions } from "../lazy/plan.js";
import {
  type Decoder,
  decodeAs,
  decodeDate,
  decodeList,
  decodeStruct,
  encodeValue,
} from "./conversion.js";
function arrowType(t: DataType): arrow.DataType {
  if (typeof t === "object") {
    if (t.kind === "List") return arrow.list(arrowType(t.inner));
    return arrow.struct(
      Object.entries(t.fields).map(([name, type]) =>
        arrow.field(name, arrowType(type)),
      ),
    );
  }
  if (t === "Datetime") return arrow.timestamp("ms", "UTC");
  return (
    {
      Null: "null",
      Boolean: "bool",
      String: "utf8",
      Binary: "binary",
      Date: "date32",
      Int32: "int32",
      UInt32: "uint32",
      Int64: "int64",
      UInt64: "uint64",
      Float64: "float64",
    } as const
  )[t];
}
// These vector layouts expose logical values through the same iterator as plain arrays.
// Keep the reader compatible with Arrow versions predating their type declarations.
type InputType =
  | arrow.DataType
  | { readonly kind: "listView" | "largeListView"; readonly child: arrow.Field }
  | {
      readonly kind: "runEndEncoded";
      readonly fields: readonly [arrow.Field, arrow.Field];
    };

function decoder(t: InputType): Decoder {
  if (typeof t === "object") {
    if (t.kind === "timestamp") return decodeDate(t.unit);
    if (t.kind === "runEndEncoded") return decoder(t.fields[1].type);
    if (t.kind === "struct")
      return decodeStruct(
        new Map(t.fields.map((f) => [f.name, decoder(f.type)])),
      );
    if (
      t.kind === "list" ||
      t.kind === "largeList" ||
      t.kind === "listView" ||
      t.kind === "largeListView" ||
      t.kind === "fixedSizeList"
    )
      return decodeList(decoder(t.child.type));
    if (t.kind === "fixedSizeBinary") return decodeAs("Binary");
    throw new InvalidOperationError(`Unsupported Arrow type ${t.kind}`);
  }
  switch (t) {
    case "null":
      return decodeAs("Null");
    case "utf8":
    case "largeUtf8":
    case "utf8View":
      return decodeAs("String");
    case "binary":
    case "largeBinary":
    case "binaryView":
      return decodeAs("Binary");
    case "bool":
      return decodeAs("Boolean");
    case "date32":
      return decodeDate("d", "Date");
    case "date64":
      return decodeDate("ms", "Date");
    case "float16":
    case "float32":
    case "float64":
      return decodeAs("Float64");
    case "int64":
      return decodeAs("Int64");
    case "uint64":
      return decodeAs("UInt64");
    case "uint32":
      return decodeAs("UInt32");
    default:
      return decodeAs("Int32");
  }
}
export function toArrow(df: DataFrame): arrow.Table {
  const data = dataOf(df);
  const schema = arrow.schema(
    Array.from(data.columns, ([name, c]) =>
      arrow.field(name, arrowType(c.dtype)),
    ),
  );
  if (!df.width)
    return new arrow.Table(schema, [
      new arrow.RecordBatch(schema, [], df.height),
    ]);
  const columns = Object.fromEntries(
    Array.from(data.columns, ([name, c]) => [
      name,
      c.values.map((x) => encodeValue(x, c.dtype, "arrow")),
    ]),
  );
  return arrow.tableFromArrays(columns, schema);
}
export function schemaFromArrow({ fields }: arrow.Schema) {
  uniqueNames(fields.map((f) => f.name));
  return Object.fromEntries(
    fields.map(({ name, type }) => [name, decoder(type).dtype]),
  );
}
export function fromArrow(data: arrow.Table | arrow.RecordBatch): DataFrame {
  const entries: [string, Column][] = data.schema.fields.map(
    ({ name, type }, i) => {
      const d = decoder(type);
      return [
        name,
        {
          dtype: d.dtype,
          values: Array.from(data.getChildAt(i)!, (x) => d.read(x)),
        },
      ];
    },
  );
  return frame(table(entries, data.numRows));
}
export interface IpcWriteOptions extends arrow.IPCWriteOptions {
  format?: "file" | "stream";
}
export function writeIpc(df: DataFrame, options: IpcWriteOptions = {}) {
  return arrow.tableToIPC(toArrow(df), options.format ?? "file", options);
}
export function readIpc(bytes: Uint8Array, options?: arrow.IPCReadOptions) {
  return fromArrow(arrow.tableFromIPC(bytes, options));
}

/** Yield one schema-bearing record even for an empty result. */
export async function* intoArrowBatches(
  input: DataFrame | LazyFrame,
  options: CollectOptions = {},
): AsyncGenerator<arrow.RecordBatch> {
  const query = "collectBatches" in input ? input : input.lazy();
  for await (const batch of query.collectBatches(options)) {
    yield* toArrow(batch).batches;
    options.signal?.throwIfAborted();
  }
}

/** Encode a lazy result as an Arrow IPC stream, observing downstream demand. */
export async function* writeIpcStream(
  input: DataFrame | LazyFrame,
  options: arrow.IPCWriteOptions & CollectOptions = {},
) {
  const records = intoArrowBatches(input, options);
  try {
    const first = await records.next();
    if (first.done) return;
    async function* batches() {
      if (!first.done) yield first.value;
      yield* records;
    }
    for await (const chunk of arrow.writeIPCStream(
      first.value.schema,
      batches(),
      options,
    )) {
      options.signal?.throwIfAborted();
      yield chunk;
      options.signal?.throwIfAborted();
    }
  } finally {
    await records.return(undefined);
  }
}
