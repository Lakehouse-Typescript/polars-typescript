// Run `npm run demo` from the repository root.

import { DataFrame, col, len, readCsv } from "polars-typescript";

const orders = readCsv(`region,sku,units
West,tea,3
East,tea,2
East,coffee,4
West,coffee,1
East,tea,
`);
const prices = new DataFrame({ sku: ["tea", "coffee"], price: [5, 8] });
const report = await orders
  .lazy()
  .filter(col("units").isNotNull())
  .join(prices, { on: "sku", validate: "m:1" })
  .withColumns(col("units").mul(col("price")).alias("revenue"))
  .groupBy("region")
  .agg(len().alias("orders"), col("units").sum(), col("revenue").sum())
  .sort("revenue", { descending: true })
  .collect();

process.stdout.write(report.writeCsv());
