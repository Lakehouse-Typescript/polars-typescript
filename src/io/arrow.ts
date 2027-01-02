import * as arrow from "arrow-typescript";
import type { Column } from "../core/types.js";
import { table } from "../core/table.js";
import { type DataFrame, frame, dataOf } from "../frame/frame.js";
import type { LazyFrame } from "../lazy/lazy.js";
import type { CollectOptions } from "../lazy/plan.js";
import { encodeValue } from "./conversion.js";
import { arrowType, decoder } from "./arrow-schema.js";
export { schemaFromArrow } from "./arrow-schema.js";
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
