import {
  type Table,
  type Column,
  type DataType,
  type Value,
  isTemporal,
  isNumeric,
  uniqueNames,
} from "../core/types.js";
import { table } from "../core/table.js";
import { aggregate, reduce, type Interpolation } from "../expr/stats.js";
import { Expr, all } from "../expr/expr.js";
import { derive } from "../expr/kernel.js";

export function summaryExpr(
  op: "sum" | "mean" | "median" | "std" | "var",
  ddof = 1,
) {
  return new Expr((schema, exclude) =>
    all()
      .resolve(schema, exclude)
      .map((k) => {
        if (
          isNumeric(k.dtype) ||
          k.dtype === "Boolean" ||
          (isTemporal(k.dtype) && (op === "mean" || op === "median"))
        )
          return reduce(k, op, { ddof });
        return derive([k], k.dtype, () => [null], {
          scalar: true,
          local: false,
        });
      }),
  );
}
export interface DescribeOptions {
  percentiles?: readonly number[];
  interpolation?: Interpolation;
}
export function describe(data: Table, options: DescribeOptions): Table {
  const quantiles = [...new Set(options.percentiles ?? [0.25, 0.5, 0.75])].sort(
    (a, b) => a - b,
  );
  if (quantiles.some((q) => !(q >= 0 && q <= 1)))
    throw new RangeError("Percentiles must be between 0 and 1");
  const labels = [
    "count",
    "null_count",
    "mean",
    "std",
    "min",
    ...quantiles.map((q) => Number((q * 100).toFixed(10)) + "%"),
    "max",
  ];
  const columns: [string, Column][] = [
    ["statistic", { dtype: "String", values: labels }],
  ];
  for (const [name, { values: v, dtype: t }] of data.columns) {
    const numeric = isNumeric(t),
      temporal = isTemporal(t),
      bool = t === "Boolean";
    const dtype: DataType = numeric || bool ? "Float64" : "String";
    const ordered = numeric || temporal || bool || t === "String";
    const count = aggregate(v, t, "count") as number;
    const values: Value[] = [
      count,
      v.length - count,
      numeric || temporal || bool ? aggregate(v, t, "mean") : null,
      numeric ? aggregate(v, t, "std") : null,
      ordered ? aggregate(v, t, "min") : null,
      ...quantiles.map((q) =>
        numeric
          ? aggregate(v, t, "quantile", {
              q,
              interpolation: options.interpolation,
            })
          : null,
      ),
      ordered ? aggregate(v, t, "max") : null,
    ];
    columns.push([
      name,
      {
        dtype,
        values: values.map((x) => {
          if (x === null) return null;
          if (dtype === "Float64") return Number(x);
          if (x instanceof Date)
            return t === "Date"
              ? x.toISOString().slice(0, 10)
              : x.toISOString();
          return String(x);
        }),
      },
    ]);
  }
  uniqueNames(columns.map(([name]) => name));
  return table(columns);
}
