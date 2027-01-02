import {
  type Table,
  type Schema,
  type Value,
  uniqueNames,
  isBig,
} from "../core/types.js";
import { table } from "../core/table.js";
import { compare, key } from "../core/values.js";
import {
  type Kernel,
  type Inputs,
  context,
  expand,
  materialize,
} from "../expr/kernel.js";
import {
  type Aggregate,
  type AggOptions,
  addNumber,
  normalizeBig,
  normalizeInt,
} from "../expr/stats.js";
import type { GroupSpec } from "../frame/group.js";
export interface Reduction {
  op: Aggregate;
  input?: Kernel;
  options?: AggOptions;
}
interface State {
  push: (x: Value) => void;
  value: () => Value;
}
function state({ op, input, options }: Reduction): State {
  const t = input?.dtype ?? "Null";
  let seen = 0,
    count = 0,
    total = 0,
    mean = 0,
    m2 = 0;
  let selected: Value = null;
  if (op === "first" || op === "last")
    return {
      push(x) {
        if (op === "last" || seen++ === 0) selected = x;
      },
      value: () => selected,
    };
  if (op === "min" || op === "max" || op === "argMin" || op === "argMax") {
    const sign = op === "min" || op === "argMin" ? 1 : -1;
    let idx: Value = null;
    return {
      push(x) {
        if (
          x !== null &&
          (selected === null ||
            (Number.isNaN(selected) && !Number.isNaN(x)) ||
            (!Number.isNaN(x) && compare(x, selected) * sign < 0))
        ) {
          selected = x;
          idx = seen;
        }
        seen++;
      },
      value: () => (op === "min" || op === "max" ? selected : idx),
    };
  }
  if (op === "all" || op === "any") {
    const seek = op === "any";
    let found = false,
      missing = false;
    return {
      push(x) {
        if (x === seek) found = true;
        if (x === null) missing = true;
      },
      value: () =>
        found ? seek : missing && options?.ignoreNulls === false ? null : !seek,
    };
  }
  if (op === "len" || op === "count" || op === "nullCount") {
    return {
      push(x) {
        if (op === "len" || (op === "count") === (x !== null)) count++;
      },
      value: () => count,
    };
  }
  if (op === "sum" || op === "product") {
    const add = op === "sum";
    if (isBig(t)) {
      let n = add ? 0n : 1n;
      return {
        push(x) {
          if (x !== null)
            n = normalizeBig(add ? n + (x as bigint) : n * (x as bigint), t);
        },
        value: () => n,
      };
    }
    total = add ? 0 : 1;
    return {
      push(x) {
        if (x !== null)
          total = add
            ? addNumber(total, Number(x), t)
            : t === "Float64"
              ? total * Number(x)
              : Math.imul(total, Number(x));
      },
      value: () => (t === "Null" ? null : add ? total : normalizeInt(total, t)),
    };
  }
  const ddof = options?.ddof ?? 1;
  return {
    push(x) {
      if (x === null) return;
      const num = Number(x),
        delta = num - mean;
      mean += delta / ++count;
      m2 += delta * (num - mean);
      total += num;
    },
    value() {
      if (op === "mean") return count ? total / count : null;
      if (count <= ddof) return null;
      const variance = m2 / (count - ddof);
      return op === "std" ? Math.sqrt(variance) : variance;
    },
  };
}
interface Bucket {
  keys: Value[];
  states: State[];
}
export function streamingReduction(
  schema: Schema,
  inputs: readonly Inputs[],
  spec?: GroupSpec,
) {
  if (spec && !("keys" in spec)) return;
  const keys = spec ? expand(spec.keys, schema) : [];
  if ((spec && !keys.length) || keys.some((k) => !k.local)) return;
  const outputs = expand(inputs, schema, new Set(keys.map((k) => k.name)));
  if (!outputs.length || outputs.some((k) => !k.reduction)) return;
  const reductions = outputs.map((k) => k.reduction!);
  const fields = [...keys, ...outputs];
  uniqueNames(fields.map((k) => k.name));
  const groups = new Map<string, Bucket>();
  const create = (values: Value[]): Bucket => ({
    keys: values,
    states: reductions.map(state),
  });
  const single = spec ? undefined : create([]);
  if (single) groups.set("", single);
  function add(data: Table) {
    const ctx = context(data);
    const groupColumns = keys.map((k) => materialize(k, ctx, data.height));
    const columns = reductions.map((r) => r.input?.run(ctx));
    for (let i = 0; i < data.height; i++) {
      let group = single;
      if (!group) {
        const values =
          groupColumns.length === 1 ? undefined : groupColumns.map((v) => v[i]);
        const id = key(values ?? groupColumns[0][i]);
        group = groups.get(id);
        if (!group) {
          group = create(values ?? [groupColumns[0][i]]);
          groups.set(id, group);
        }
      }
      for (let j = 0; j < columns.length; j++)
        group.states[j].push(columns[j]?.[i] ?? null);
    }
  }
  function finish() {
    const buckets = [...groups.values()];
    return table(
      fields.map(
        ({ name, dtype }, i) =>
          [
            name,
            {
              dtype,
              values: buckets.map((g) =>
                i < keys.length ? g.keys[i] : g.states[i - keys.length].value(),
              ),
            },
          ] as const,
      ),
    );
  }
  return { deps: fields.flatMap((k) => k.deps), add, finish };
}
