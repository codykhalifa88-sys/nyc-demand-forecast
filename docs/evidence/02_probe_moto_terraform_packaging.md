# Probe R2 — moto + Terraform + Lambda packaging

Date: 2026-08-03

**Verdict: PASS**, with one documented limitation and three corrections to the plan.

## Part 1 — Terraform apply against moto

moto 5.2.2 (`python3 -m moto.server -p 5000`), Terraform v1.15.8 (vendored binary copied
from `gulf-airspace-traffic-monitor/bin/`). Provider block reused near-verbatim, including
the `s3_use_path_style` override.

**7 of 8 resources applied successfully**, verified with boto3 *independently of Terraform
state* (so this is not just Terraform believing its own bookkeeping):

```
  s3 buckets      : ['nyc-demand-artifacts']
  dynamodb        : ['nyc-demand-features']
  iam roles       : ['nyc-demand-lambda']
  log groups      : ['/aws/lambda/nyc-demand-forecast']
  cw alarms       : ['nyc-demand-mase-high']
  sns topics      : 1
  http apis       : ['nyc-demand-api']
```

The two resources the plan flagged as most uncertain — **API Gateway v2** and **CloudWatch
metric alarms** — both applied cleanly. That was the main risk to the "IaC genuinely
applied locally" evidence, and it is now retired.

### The one failure: `aws_budgets_budget`

```
Error: unexpected format for ID (:nyc-demand-monthly), expected AccountID:BudgetName
```

Root cause: `skip_requesting_account_id = true` (required for the moto provider config)
means the provider never resolves an account ID, so the composite resource ID is built as
`:nyc-demand-monthly` with an empty account. Setting `account_id` explicitly does not
recover it once the resource is in state with the malformed ID — `terraform state rm` is
required first, and a subsequent apply then hangs retrying against moto.

**This is acceptable and does not threaten the plan**, because Budgets is deliberately the
*first* thing applied against **real AWS** in the guardrails module — the real-AWS path is
the one that matters for cost safety, and it is never exercised locally anyway. Handling:
put it behind an `enable_budgets` gate (the idiom already used in
`gulf-airspace-traffic-monitor`), defaulting off for moto, and state plainly in the README
which resources were **applied** against moto versus only **validated**.

fakecloud was not needed and remains unused. It stays out of the project.

## Part 2 — Lambda packaging (three corrections to the plan)

The plan asserted the serving dependency closure was "exactly `lightgbm + numpy` ~= 24MB".
**That is wrong**, in three separate ways.

### Correction 1 — scipy is a hard, unconditional dependency of LightGBM

`lightgbm/basic.py:18` is a bare `import scipy.sparse`, not guarded by try/except.
LightGBM 4.7 additionally imports `narwhals`. So the true minimum closure is
**lightgbm + numpy + scipy + narwhals**.

Confirmed by running with only `lightgbm + numpy` on the path:
`ModuleNotFoundError: No module named 'scipy'`.

sklearn, however, **is** genuinely excludable — it is only needed for the `LGBMRegressor`
sklearn-API wrapper, and the serving path uses `Booster` directly. Dropping it saves ~50MB.
The plan's *reasoning* (keep sklearn out) was right; its *mechanism* (assume pip won't
install it) was not — pip pulls it transitively unless `--no-deps` is used.

### Correction 2 — the platform tag silently downgrades LightGBM

`--platform manylinux2014_x86_64` resolves to **lightgbm 3.3.5**, not 4.7, because 4.7 only
publishes `manylinux_2_28` wheels. This is silent: pip reports success. A model trained
locally on 4.7 and served by 3.3.5 is a real compatibility hazard.

Lambda's `python3.12` runtime is Amazon Linux 2023 (glibc 2.34+), so the correct tag is
**`manylinux_2_28_x86_64`**. Verified to install lightgbm 4.7.0.

### Correction 3 — real sizes are ~7x the estimate, but still fit

| build | unzipped | zipped |
|---|---|---|
| naive (`pip install lightgbm numpy`, pulls scipy+sklearn) | **273 MB** | — |
| `--no-deps`, + scipy + narwhals, raw | 224 MB | — |
| after safe strip (`__pycache__`, `scipy/**/tests`) | **161 MB** | **49 MB** |

**161MB against Lambda's 250MB unzipped limit — PASS.** The naive build at 273MB would
have *exceeded* the limit, so this probe caught a genuine blocker.

Note on stripping: deleting all `tests/` directories breaks the package.
`scipy._lib.array_api_compat` does `from numpy import *`, which triggers `numpy.testing`,
which imports `numpy._core.tests._natype`. **Strip scipy's tests only, never numpy's.**

Zipped is 49MB, one megabyte under the 50MB *direct-upload* ceiling. Deploy via S3
(`s3_bucket`/`s3_key`) regardless, which removes that ceiling entirely and leaves only the
250MB unzipped limit binding.

### Measured performance (with the real package)

```
cold import (lightgbm + numpy):  1072 ms
warm Booster.predict():          0.06 ms/call
```

Warm inference is far better than the plan's "sub-50ms" target. **Cold start is ~3.5x the
plan's 300ms estimate**, so the README's cold-start numbers must come from real CloudWatch
REPORT lines rather than this projection. Module-scope booster caching is not optional.

## Consequences for the plan

1. `requirements-serving.txt` must list `lightgbm>=4.7`, `numpy`, `scipy`, `narwhals` — and
   the packaging script must use `--no-deps` plus `--platform manylinux_2_28_x86_64`.
2. `scripts/package_lambda.sh` asserts unzipped < 250MB and prints both sizes; the strip step
   must exclude `numpy/**/tests` explicitly.
3. Budget resource goes behind `enable_budgets`, default off for moto.
4. Cold-start claims wait for real CloudWatch data.
