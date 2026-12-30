import * as arrow from "arrow-typescript";
import { SchemaError } from "../core/types.js";
import { dataOf } from "../frame/frame.js";
import { lazy } from "../lazy/lazy.js";
import type { ReadRequest, Source } from "../lazy/plan.js";
import { fromArrow, readIpc, schemaFromArrow } from "./arrow.js";

type Records = Iterable<arrow.RecordBatch> | AsyncIterable<arrow.RecordBatch>;

/** Open a fresh sequence per action. A zero-row record supplies an empty schema. */
export type ArrowBatchSource = (options: {
  batchSize: number;
  signal?: AbortSignal;
}) => Records;

async function* decode(
  records: Records,
  req: ReadRequest,
  expected?: arrow.Schema,
) {
  let remaining = req.limit ?? Infinity;
  const size = req.batchSize ?? 8192;
  for await (const record of records) {
    req.signal?.throwIfAborted();
    if (expected && !arrow.schemaEquals(expected, record.schema)) {
      throw new SchemaError(
        "Arrow record batch schema changed during the scan",
      );
    }
    const projected = req.columns ? record.select(req.columns) : record;
    for (let start = 0; start < projected.numRows; start += size) {
      const end = Math.min(start + size, start + remaining, projected.numRows);
      const part =
        start === 0 && end === projected.numRows
          ? projected
          : projected.slice(start, end);
      yield dataOf(fromArrow(part));
      req.signal?.throwIfAborted();
      remaining -= end - start;
      if (!remaining) return;
    }
  }
}

function staticSource(data: arrow.Table | arrow.RecordBatch): Source {
  const records = "batches" in data ? data.batches : [data];
  return {
    label: "ARROW SCAN",
    schema: schemaFromArrow(data.schema),
    sync: () => dataOf(fromArrow(data)),
    read: (req) => decode(records, req),
  };
}

async function* iterate(records: Records) {
  yield* records;
}

/** Slice and project Arrow vectors before converting the requested cells. */
export function scanArrow(
  input: arrow.Table | arrow.RecordBatch | ArrowBatchSource,
) {
  if (typeof input !== "function") return lazy(staticSource(input));
  return lazy({
    label: "ARROW SCAN",
    async open({ signal, batchSize = 8192 }) {
      const cursor = iterate(input({ signal, batchSize }));
      async function close() {
        await cursor.return(undefined);
      }
      try {
        // The planner needs the schema before it can push projections and limits.
        const first = await cursor.next();
        signal?.throwIfAborted();
        if (first.done) {
          throw new SchemaError(
            "An empty Arrow source must yield a zero-row record batch with its schema",
          );
        }
        const schema = first.value.schema;
        async function* records() {
          if (!first.done) yield first.value;
          yield* cursor;
        }
        return {
          source: {
            label: "ARROW SCAN",
            schema: schemaFromArrow(schema),
            read: (req) => decode(records(), req, schema),
          },
          close,
        };
      } catch (error) {
        await close();
        throw error;
      }
    },
  });
}

const magic = new TextEncoder().encode("ARROW1");

function* fileRecords(file: arrow.IPCFile) {
  for (let i = 0; i < file.numRecordBatches; i++) yield file.readBatch(i);
}

export function scanIpc(bytes: Uint8Array, options?: arrow.IPCReadOptions) {
  return lazy({
    label: "IPC SCAN",
    sync: () => dataOf(readIpc(bytes, options)),
    async open() {
      const close = async () => {};
      if (!magic.every((byte, i) => bytes[i] === byte)) {
        return {
          source: staticSource(arrow.tableFromIPC(bytes, options)),
          close,
        };
      }
      const file = arrow.openIPCFile(bytes, options);
      return {
        source: {
          label: "IPC SCAN",
          schema: schemaFromArrow(file.schema),
          read({ columns, ...req }) {
            const projected = columns
              ? arrow.openIPCFile(bytes, { ...options, columns })
              : file;
            return decode(fileRecords(projected), req);
          },
        },
        close,
      };
    },
  });
}
