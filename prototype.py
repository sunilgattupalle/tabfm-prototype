"""Zero-shot tabular ML prototype built on Google's TabFM.

Usage:
  python prototype.py classify --csv data.csv --target label
  python prototype.py regress  --csv data.csv --target price
  python prototype.py impute   --csv data.csv --out filled.csv

classify/regress: if --test-csv is omitted, an 80/20 split of --csv is used
and accuracy (classify) or MAE/RMSE (regress) is printed. If --test-csv is
given, predictions for it are written to --out (default: predictions.csv).

impute: for every column containing missing values, rows with a value in
that column become in-context training data and rows missing it are
predicted zero-shot (classification for object/categorical dtypes,
regression for numeric dtypes). Result is written to --out
(default: imputed.csv).
"""

import argparse

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

import tabfm
from tabfm import TabFMClassifier, TabFMRegressor


def load_backend(model_type, backend):
  if backend == "pytorch":
    return tabfm.tabfm_v1_0_0_pytorch.load(model_type=model_type)
  return tabfm.tabfm_v1_0_0_jax.load(model_type=model_type)


def cmd_classify(args):
  df = pd.read_csv(args.csv)
  X, y = df.drop(columns=[args.target]), df[args.target]

  model = load_backend("classification", args.backend)
  clf = TabFMClassifier(model=model)

  if args.test_csv:
    X_train, y_train = X, y
    X_test = pd.read_csv(args.test_csv)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    out = X_test.copy()
    out[f"{args.target}_pred"] = preds
    out.to_csv(args.out or "predictions.csv", index=False)
    print(f"Wrote predictions to {args.out or 'predictions.csv'}")
  else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print("Sample predictions:", preds[:10])


def cmd_regress(args):
  df = pd.read_csv(args.csv)
  X, y = df.drop(columns=[args.target]), df[args.target]

  model = load_backend("regression", args.backend)
  reg = TabFMRegressor(model=model)

  if args.test_csv:
    reg.fit(X, y)
    X_test = pd.read_csv(args.test_csv)
    preds = reg.predict(X_test)
    out = X_test.copy()
    out[f"{args.target}_pred"] = preds
    out.to_csv(args.out or "predictions.csv", index=False)
    print(f"Wrote predictions to {args.out or 'predictions.csv'}")
  else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0
    )
    reg.fit(X_train, y_train)
    preds = reg.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"MAE: {mae:.4f}  RMSE: {rmse:.4f}")
    print("Sample predictions:", preds[:10])


def cmd_impute(args):
  df = pd.read_csv(args.csv)
  filled = df.copy()

  cls_model, reg_model = None, None
  for col in df.columns:
    missing = df[col].isna()
    if not missing.any():
      continue

    other_cols = [c for c in df.columns if c != col]
    train_rows = df.loc[~missing]
    predict_rows = df.loc[missing, other_cols]

    if not is_numeric_dtype(df[col]):
      if cls_model is None:
        cls_model = load_backend("classification", args.backend)
      model = TabFMClassifier(model=cls_model)
    else:
      if reg_model is None:
        reg_model = load_backend("regression", args.backend)
      model = TabFMRegressor(model=reg_model)

    model.fit(train_rows[other_cols], train_rows[col])
    preds = model.predict(predict_rows)
    filled.loc[missing, col] = preds
    print(f"Imputed {missing.sum()} missing values in '{col}'")

  out_path = args.out or "imputed.csv"
  filled.to_csv(out_path, index=False)
  print(f"Wrote imputed dataset to {out_path}")


def build_parser():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--backend", choices=["pytorch", "jax"], default="pytorch"
  )
  sub = parser.add_subparsers(dest="command", required=True)

  p_cls = sub.add_parser("classify", help="Zero-shot classification")
  p_cls.add_argument("--csv", required=True)
  p_cls.add_argument("--target", required=True)
  p_cls.add_argument("--test-csv")
  p_cls.add_argument("--out")
  p_cls.set_defaults(func=cmd_classify)

  p_reg = sub.add_parser("regress", help="Zero-shot regression")
  p_reg.add_argument("--csv", required=True)
  p_reg.add_argument("--target", required=True)
  p_reg.add_argument("--test-csv")
  p_reg.add_argument("--out")
  p_reg.set_defaults(func=cmd_regress)

  p_imp = sub.add_parser("impute", help="Zero-shot missing value imputation")
  p_imp.add_argument("--csv", required=True)
  p_imp.add_argument("--out")
  p_imp.set_defaults(func=cmd_impute)

  return parser


def main():
  args = build_parser().parse_args()
  args.func(args)


if __name__ == "__main__":
  main()
